"""Unattended, idle-triggered batch compression with a live status file.

A LaunchAgent runs ``compress-vid-auto tick`` every minute. ``tick`` is cheap: it
decides whether to start (the Mac has been idle long enough, or half an hour has
passed and memory is plentiful) and, if so, runs the batch in the foreground so
launchd never starts a second copy. The batch compresses the episodes in reverse
order into a separate folder, never touching the originals, and writes progress to
``state.json`` for the floating Swift panel (``automation/notifier``) to display.

Pause and Cancel are driven by the panel with signals: ``SIGSTOP``/``SIGCONT`` to the
runner's process group (the runner makes itself the group leader) and ``SIGTERM`` to
cancel, which this module turns into a clean ``SystemExit``. Finished encode chunks and
CRF-search results are kept, so the next batch resumes the cancelled episode.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from types import FrameType
from typing import Annotated, Any

import typer
from loguru import logger

from compress_vid.lock import AlreadyCompressingError, compression_lock
from compress_vid.pipeline import Options, Result, Status, compress_file
from compress_vid.reporter import ProgressReporter, Stage
from compress_vid.resume import is_resume_artifact, prune_stale

APP_DIR = Path.home() / "Library" / "Application Support" / "compress-vid-auto"
SOURCE_DIR = Path.home() / "Movies" / "TV" / "Media.localized" / "TV Shows" / "SAO Abridged"
DEST_DIR = Path.home() / "Movies" / "SAO Abridged (compressed)"

#: Share of one file's progress bar owned by each stage (sums to 1).
STAGE_WEIGHTS: dict[Stage, float] = {
    Stage.DOWNLOAD: 0.0,  # rare (evicted iCloud file) and unpredictable, so it earns no share
    Stage.PROBE: 0.01,
    Stage.SEARCH: 0.30,
    Stage.ENCODE: 0.64,
    Stage.TAGS: 0.01,
    Stage.VERIFY: 0.04,
}
_STAGE_ORDER = list(STAGE_WEIGHTS)


@dataclass(frozen=True, slots=True)
class AutoConfig:
    """Where things live and when a run may start.

    Attributes:
        source: Folder holding the ``Season N`` directories.
        dest: Folder the compressed copies are written to (mirrors ``source``).
        app_dir: Holds state, ledger, lock, snooze and logs.
        idle_seconds: Start after this much keyboard/mouse inactivity.
        interval_seconds: Otherwise start at most this often, if memory allows.
        min_free_percent: ``kern.memorystatus_level`` needed for the interval trigger.
        snooze_hours: How long Cancel suppresses automatic starts.
        notifier: Path to the notification app's executable (optional).

    """

    source: Path = SOURCE_DIR
    dest: Path = DEST_DIR
    app_dir: Path = APP_DIR
    idle_seconds: float = 20 * 60
    interval_seconds: float = 30 * 60
    min_free_percent: int = 30
    snooze_hours: float = 6.0
    notifier: Path = APP_DIR / "CompressVidNotifier.app/Contents/MacOS/CompressVidNotifier"

    @property
    def state_path(self) -> Path:
        """JSON file the panel polls."""
        return self.app_dir / "state.json"

    @property
    def ledger_path(self) -> Path:
        """JSON file recording finished episodes."""
        return self.app_dir / "ledger.json"

    @property
    def lock_path(self) -> Path:
        """Lock file guaranteeing a single running batch."""
        return self.app_dir / "run.lock"

    @property
    def snooze_path(self) -> Path:
        """File holding the epoch time until which automatic starts are suppressed."""
        return self.app_dir / "snooze_until"

    @property
    def last_start_path(self) -> Path:
        """File holding the epoch time the last batch started."""
        return self.app_dir / "last_start"


# --------------------------------------------------------------------------- gate


def idle_seconds() -> float:
    """Seconds since the last keyboard or mouse input (0 if it cannot be read)."""
    proc = subprocess.run(
        ["/usr/sbin/ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, check=False
    )
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', proc.stdout)
    return int(match.group(1)) / 1e9 if match else 0.0


def free_memory_percent() -> int:
    """Percentage of memory macOS considers available (``kern.memorystatus_level``)."""
    proc = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_level"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return 0


@dataclass(frozen=True, slots=True)
class Decision:
    """Whether to start a batch now, and why (or why not)."""

    start: bool
    reason: str


def decide(
    *,
    now: float,
    idle: float,
    free_percent: int,
    last_start: float | None,
    cfg: AutoConfig,
) -> Decision:
    """Apply the trigger rules.

    Start when the Mac has been idle for ``cfg.idle_seconds``; otherwise start when
    ``cfg.interval_seconds`` have passed since the last start and at least
    ``cfg.min_free_percent`` of memory is available. With no recorded last start the
    clock is only started (the caller records ``now``), so installing never runs at once.
    """
    if idle >= cfg.idle_seconds:
        return Decision(True, f"idle for {idle / 60:.0f} min")
    if last_start is None:
        return Decision(False, "no previous start recorded; starting the 30 min clock")
    waited = now - last_start
    if waited < cfg.interval_seconds:
        return Decision(
            False,
            f"busy (idle {idle / 60:.1f} min); next interval in "
            f"{(cfg.interval_seconds - waited) / 60:.0f} min",
        )
    if free_percent < cfg.min_free_percent:
        return Decision(False, f"interval elapsed but only {free_percent}% memory available")
    return Decision(True, f"{waited / 60:.0f} min since last start, {free_percent}% memory free")


# ---------------------------------------------------------------- files and state


def list_episodes(source: Path) -> list[Path]:
    """All episodes under ``source`` in reverse order (last season, last episode first)."""
    files = [
        p
        for p in source.rglob("*.mp4")
        if not p.name.startswith(".") and not is_resume_artifact(p.relative_to(source))
    ]
    return sorted(files, key=lambda p: (p.parent.name, p.name), reverse=True)


def destination(cfg: AutoConfig, src: Path) -> Path:
    """Output path for ``src``, mirroring its place under ``cfg.source``."""
    return cfg.dest / src.relative_to(cfg.source)


def episode_title(path: Path) -> str:
    """Display title for an episode file: ``09 Episode 20.mp4`` -> ``Episode 20``."""
    return re.sub(r"^\d+\s+", "", path.stem)


def read_epoch(path: Path) -> float | None:
    """Read a float epoch time from ``path`` (``None`` if absent or malformed)."""
    try:
        return float(path.read_text().strip())
    except OSError, ValueError:
        return None


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def snoozed(cfg: AutoConfig, now: float) -> bool:
    """Whether automatic starts are currently suppressed (after Cancel)."""
    until = read_epoch(cfg.snooze_path)
    return until is not None and now < until


class Ledger:
    """Persistent record of how each episode ended, so reruns skip finished work."""

    def __init__(self, path: Path) -> None:
        """Load the ledger at ``path`` (empty if it does not exist yet)."""
        self.path = path
        self.entries: dict[str, dict[str, Any]] = {}
        try:
            self.entries = json.loads(path.read_text())
        except OSError, ValueError:
            self.entries = {}

    def is_done(self, src: Path) -> bool:
        """Whether ``src`` needs no further work.

        Failed files are always retried: thanks to saved progress a retry resumes
        where the previous attempt stopped instead of starting over.
        """
        entry = self.entries.get(str(src))
        return entry is not None and entry["status"] != Status.FAILED.value

    def record(self, src: Path, status: str, detail: str) -> None:
        """Record the outcome for ``src`` and save (``attempts`` counts failures in a row)."""
        previous = self.entries.get(str(src), {})
        attempts = previous.get("attempts", 0) + 1 if status == Status.FAILED.value else 0
        self.entries[str(src)] = {
            "status": status,
            "detail": detail,
            "attempts": attempts,
            "at": time.time(),
        }
        write_atomic(self.path, json.dumps(self.entries, indent=2))

    def done_count(self, episodes: list[Path]) -> int:
        """Number of ``episodes`` that are done."""
        return sum(self.is_done(e) for e in episodes)


class AlreadyRunningError(RuntimeError):
    """Raised when another batch holds the run lock."""


@contextmanager
def run_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive non-blocking ``flock`` on ``path`` for the duration.

    Raises:
        AlreadyRunningError: If another process holds the lock.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise AlreadyRunningError("another batch is already running") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@dataclass(slots=True)
class RunState:
    """Contents of ``state.json`` (what the panel shows)."""

    state: str = "idle"
    pid: int = field(default_factory=os.getpid)
    pgid: int = 0
    total: int = 0
    completed: int = 0
    index: int = 0
    episode: str = ""
    stage: str = ""
    detail: str = ""
    fraction: float = 0.0
    file_started_at: float = 0.0
    updated_at: float = 0.0
    last_result: str = ""


class StatusWriter:
    """A :class:`~compress_vid.reporter.ProgressReporter` that publishes ``state.json``.

    Per-file progress is the weighted sum of the stages so the bar (and the ETA the
    panel derives from it) moves sensibly through the CRF search and the encode.
    """

    def __init__(self, path: Path, state: RunState, min_interval: float = 0.25) -> None:
        """Create a writer for ``path`` starting from ``state``."""
        self.path = path
        self.state = state
        self._min_interval = min_interval
        self._last_write = 0.0
        self._stage: Stage | None = None
        self._stage_total = 1.0

    def write(self, force: bool = True) -> None:
        """Publish the current state (throttled unless ``force``)."""
        now = time.time()
        if not force and now - self._last_write < self._min_interval:
            return
        self._last_write = self.state.updated_at = now
        write_atomic(self.path, json.dumps(asdict(self.state)))

    def _base(self, stage: Stage) -> float:
        """Progress already earned by the stages before ``stage``."""
        return sum(STAGE_WEIGHTS[s] for s in _STAGE_ORDER[: _STAGE_ORDER.index(stage)])

    def start_batch(self, files: int, total_bytes: int) -> None:
        """Ignored; the batch size comes from the episode list."""

    def start_file(self, name: str, size: int) -> None:
        """Reset the per-file progress."""
        self.state.fraction = 0.0
        self.state.stage = ""
        self.state.detail = ""
        self.state.file_started_at = time.time()
        self.write()

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        """Begin ``stage`` with ``total`` steps."""
        self._stage, self._stage_total = stage, max(total, 1e-9)
        self.state.stage = stage.value
        self.state.detail = detail
        self.state.fraction = self._base(stage)
        self.write()

    def advance_stage(self, completed: float, detail: str = "") -> None:
        """Move the current stage forward."""
        if self._stage is None:
            return
        inner = min(max(completed / self._stage_total, 0.0), 1.0)
        self.state.fraction = self._base(self._stage) + STAGE_WEIGHTS[self._stage] * inner
        self.state.detail = detail
        self.write(force=False)

    def finish_stage(self, detail: str = "") -> None:
        """Mark the current stage complete."""
        if self._stage is None:
            return
        self.state.fraction = self._base(self._stage) + STAGE_WEIGHTS[self._stage]
        self.state.detail = detail or self.state.detail
        self._stage = None
        self.write()

    def finish_file(self, status: str, detail: str, size: int) -> None:
        """Mark the file complete (the panel fades its bar to grey)."""
        self.state.fraction = 1.0
        self.state.last_result = f"{status}: {detail}" if detail else status
        self.write()


# ------------------------------------------------------------------------ runner


def _raise_exit(signum: int, frame: FrameType | None) -> None:
    """Signal handler turning SIGTERM into ``SystemExit`` so ``finally`` blocks run."""
    raise SystemExit(128 + signum)


def _spawn_detached(cmd: list[str]) -> None:
    """Start ``cmd`` in its own session so Pause (SIGSTOP of our group) never freezes it."""
    try:
        subprocess.Popen(
            cmd,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        logger.warning("could not start {}: {}", cmd[0], exc)


def run_batch(
    cfg: AutoConfig,
    options: Options,
    *,
    compress: Callable[..., Result] = compress_file,
    launch_ui: bool = True,
) -> list[Result]:
    """Compress every pending episode, newest first, publishing progress.

    Args:
        cfg: Paths and thresholds.
        options: Compression settings passed to the pipeline.
        compress: The per-file function (injectable for tests).
        launch_ui: Start the panel and a ``caffeinate`` assertion.

    Returns:
        The results of the files processed in this run.

    Raises:
        AlreadyRunningError: If another batch holds the lock.
        SystemExit: When cancelled by SIGTERM (after cleanup).

    """
    try:
        # One batch at a time, and never alongside a manual `compress-vid` run: the
        # compression lock is held for the whole batch so only one episode is in flight.
        with run_lock(cfg.lock_path), compression_lock():
            return _run_locked(cfg, options, compress, launch_ui)
    except AlreadyCompressingError as exc:
        raise AlreadyRunningError(str(exc)) from exc


def _run_locked(
    cfg: AutoConfig,
    options: Options,
    compress: Callable[..., Result],
    launch_ui: bool,
) -> list[Result]:
    """Body of :func:`run_batch`, run while holding both locks."""
    options = replace(options, prune_root=cfg.dest)
    with suppress(OSError):
        os.setpgrp()  # become a group leader so the panel can stop/continue us as a unit
    old = signal.signal(signal.SIGTERM, _raise_exit)
    episodes = list_episodes(cfg.source)
    ledger = Ledger(cfg.ledger_path)
    state = RunState(state="running", pgid=os.getpgrp(), total=len(episodes))
    state.completed = ledger.done_count(episodes)
    writer = StatusWriter(cfg.state_path, state)
    write_atomic(cfg.last_start_path, str(time.time()))
    writer.write()
    if launch_ui:
        _spawn_detached(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
        if cfg.notifier.exists():
            _spawn_detached([str(cfg.notifier), "--app-dir", str(cfg.app_dir)])
    results: list[Result] = []
    try:
        for position, src in enumerate(episodes, start=1):
            if ledger.is_done(src):
                continue
            state.index, state.episode = position, episode_title(src)
            reporter: ProgressReporter = writer
            result = compress(src, destination(cfg, src), options, reporter)
            results.append(result)
            ledger.record(src, result.status.value, result.summary())
            state.completed = ledger.done_count(episodes)
            writer.write()
        # Everything is done, so nothing may stay half-finished, except the last failed
        # episode (each new episode already pruned the ones before it), which can resume.
        failed = next((r for r in reversed(results) if r.status is Status.FAILED), None)
        keep = destination(cfg, failed.source) if failed else None
        for leftover in prune_stale(cfg.dest, keep=keep):
            logger.info("removed leftover {}", leftover)
        state.state, state.stage, state.detail, state.fraction = "complete", "", "", 1.0
    except SystemExit, KeyboardInterrupt:
        state.state, state.detail = "cancelled", ""
        raise
    except BaseException:
        state.state = "failed"
        raise
    finally:
        writer.write()
        signal.signal(signal.SIGTERM, old)
    return results


# --------------------------------------------------------------------------- CLI

app = typer.Typer(help="Idle-triggered batch compression for SAO Abridged.", no_args_is_help=True)


@dataclass(slots=True)
class _Ctx:
    """Options shared by every sub-command."""

    cfg: AutoConfig
    options: Options


@app.callback()
def _main(
    ctx: typer.Context,
    source: Annotated[Path, typer.Option(help="Folder with the season directories.")] = SOURCE_DIR,
    dest: Annotated[Path, typer.Option(help="Where compressed copies go.")] = DEST_DIR,
    app_dir: Annotated[Path, typer.Option(help="State, ledger and log folder.")] = APP_DIR,
    crf: Annotated[int | None, typer.Option(help="Fixed CRF (testing only).")] = None,
    preset: Annotated[str, typer.Option(help="x265 preset.")] = "slow",
) -> None:
    """Collect shared options."""
    cfg = AutoConfig(
        source=source,
        dest=dest,
        app_dir=app_dir,
        notifier=app_dir / "CompressVidNotifier.app/Contents/MacOS/CompressVidNotifier",
    )
    ctx.obj = _Ctx(cfg, Options(crf=crf, preset=preset))
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} {level:<7} {message}")
    logger.add(app_dir / "logs" / "auto.log", rotation="5 MB", retention=5, level="DEBUG")


def _run(ctx_obj: _Ctx) -> None:
    """Run a batch, translating the outcomes into exit codes."""
    try:
        run_batch(ctx_obj.cfg, ctx_obj.options)
    except AlreadyRunningError:
        logger.info("a batch is already running")
    except SystemExit:
        logger.warning("cancelled")
        raise


@app.command()
def tick(
    ctx: typer.Context,
    force: Annotated[bool, typer.Option(help="Skip the idle/memory gate.")] = False,
) -> None:
    """Start a batch if the trigger rules say so (this is what launchd runs)."""
    obj: _Ctx = ctx.obj
    cfg, now = obj.cfg, time.time()
    ledger = Ledger(cfg.ledger_path)
    pending = [e for e in list_episodes(cfg.source) if not ledger.is_done(e)]
    if not pending:
        logger.debug("nothing left to compress")
        return
    if snoozed(cfg, now) and not force:
        logger.debug("snoozed after cancel")
        return
    decision = Decision(True, "forced")
    if not force:
        decision = decide(
            now=now,
            idle=idle_seconds(),
            free_percent=free_memory_percent(),
            last_start=read_epoch(cfg.last_start_path),
            cfg=cfg,
        )
        if read_epoch(cfg.last_start_path) is None:
            write_atomic(cfg.last_start_path, str(now))
    if not decision.start:
        logger.debug("not starting: {}", decision.reason)
        return
    logger.info("starting batch ({}; {} episodes pending)", decision.reason, len(pending))
    cfg.snooze_path.unlink(missing_ok=True)
    _run(obj)


@app.command()
def run(ctx: typer.Context) -> None:
    """Start a batch right now, ignoring the gate and any snooze."""
    obj: _Ctx = ctx.obj
    obj.cfg.snooze_path.unlink(missing_ok=True)
    _run(obj)


@app.command()
def status(ctx: typer.Context) -> None:
    """Print the current state file."""
    obj: _Ctx = ctx.obj
    try:
        typer.echo(obj.cfg.state_path.read_text())
    except OSError:
        typer.echo("no state yet")


@app.command()
def snooze(
    ctx: typer.Context,
    hours: Annotated[float, typer.Option(help="Hours to suppress automatic starts.")] = 6.0,
) -> None:
    """Suppress automatic starts for a while (``--hours 0`` clears the snooze)."""
    obj: _Ctx = ctx.obj
    if hours <= 0:
        obj.cfg.snooze_path.unlink(missing_ok=True)
        typer.echo("snooze cleared")
        return
    write_atomic(obj.cfg.snooze_path, str(time.time() + hours * 3600))
    typer.echo(f"snoozed for {hours:g} h")


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
