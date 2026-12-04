"""Tests for the idle-triggered batch runner."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from compress_vid import auto
from compress_vid.auto import (
    AlreadyRunningError,
    AutoConfig,
    Ledger,
    RunState,
    StatusWriter,
    decide,
    destination,
    episode_title,
    list_episodes,
    read_epoch,
    run_batch,
    run_lock,
    snoozed,
)
from compress_vid.lock import compression_lock
from compress_vid.pipeline import Options, Result, Status
from compress_vid.reporter import Stage


@pytest.fixture
def cfg(tmp_path: Path) -> AutoConfig:
    """A config rooted in a temporary tree with two seasons of fake episodes."""
    source = tmp_path / "src"
    for season, names in {
        "Season 1": ["01 Episode 1", "02 Episode 2"],
        "Season 2": ["01 Episode 3"],
    }.items():
        (source / season).mkdir(parents=True)
        for name in names:
            (source / season / f"{name}.mp4").write_bytes(b"x" * 10)
    return AutoConfig(source=source, dest=tmp_path / "dest", app_dir=tmp_path / "app")


def test_decide_idle_triggers_regardless_of_interval(cfg: AutoConfig) -> None:
    """20 minutes idle starts a batch even right after the last one."""
    d = decide(now=1000, idle=1300, free_percent=0, last_start=999, cfg=cfg)
    assert d.start


def test_decide_interval_needs_memory(cfg: AutoConfig) -> None:
    """The half-hour trigger starts only when memory is available."""
    low = decide(now=5000, idle=10, free_percent=10, last_start=1000, cfg=cfg)
    ok = decide(now=5000, idle=10, free_percent=60, last_start=1000, cfg=cfg)
    assert not low.start
    assert "memory" in low.reason
    assert ok.start


def test_decide_waits_for_interval_and_never_starts_on_first_tick(cfg: AutoConfig) -> None:
    """Too soon, or no recorded start, means no start."""
    assert not decide(now=1500, idle=10, free_percent=90, last_start=1000, cfg=cfg).start
    assert not decide(now=1500, idle=10, free_percent=90, last_start=None, cfg=cfg).start


def test_list_episodes_is_reverse_order(cfg: AutoConfig) -> None:
    """Newest season and highest episode number come first."""
    hidden = cfg.source / "Season 1" / ".01 Episode 1.mp4.resume"
    hidden.mkdir()
    (hidden / "chunk0000.mp4").write_bytes(b"x")  # leftover chunk, not an episode
    names = [f"{p.parent.name}/{p.name}" for p in list_episodes(cfg.source)]
    assert names == [
        "Season 2/01 Episode 3.mp4",
        "Season 1/02 Episode 2.mp4",
        "Season 1/01 Episode 1.mp4",
    ]


def test_destination_mirrors_tree_and_title_strips_number(cfg: AutoConfig) -> None:
    """Outputs keep the relative path; titles drop the sort prefix."""
    src = cfg.source / "Season 2" / "09 Episode 20.mp4"
    assert destination(cfg, src) == cfg.dest / "Season 2" / "09 Episode 20.mp4"
    assert episode_title(src) == "Episode 20"


def test_ledger_roundtrip_and_failures_always_retry(tmp_path: Path) -> None:
    """Finished files are done; failed files are retried however often they fail."""
    path = tmp_path / "ledger.json"
    src = Path("/a/b.mp4")
    ledger = Ledger(path)
    assert not ledger.is_done(src)
    for _ in range(10):
        ledger.record(src, Status.FAILED.value, "boom")
    reloaded = Ledger(path)
    assert not reloaded.is_done(src)  # persisted, and never given up on
    assert reloaded.entries[str(src)]["attempts"] == 10
    ledger.record(src, Status.COMPRESSED.value, "ok")
    assert ledger.is_done(src)
    assert ledger.done_count([src, Path("/c.mp4")]) == 1


def test_snooze_and_read_epoch(cfg: AutoConfig) -> None:
    """A future epoch in the snooze file suppresses starts; junk is ignored."""
    assert not snoozed(cfg, 100)
    auto.write_atomic(cfg.snooze_path, "200")
    assert snoozed(cfg, 100)
    assert not snoozed(cfg, 300)
    cfg.snooze_path.write_text("junk")
    assert read_epoch(cfg.snooze_path) is None


def test_run_lock_is_exclusive(tmp_path: Path) -> None:
    """A second holder of the lock is refused."""
    lock = tmp_path / "run.lock"
    with run_lock(lock), pytest.raises(AlreadyRunningError), run_lock(lock):
        pass
    with run_lock(lock):  # released afterwards
        pass


def test_status_writer_weights_stages(tmp_path: Path) -> None:
    """Fraction follows the stage weights and finishing a file reaches 1.0."""
    path = tmp_path / "state.json"
    writer = StatusWriter(path, RunState(state="running", total=3), min_interval=0)
    writer.start_file("a.mp4", 1)
    writer.start_stage(Stage.SEARCH, 4)
    writer.advance_stage(2, "CRF 22")
    data: dict[str, Any] = json.loads(path.read_text())
    assert data["stage"] == "Find CRF"
    assert data["detail"] == "CRF 22"
    assert data["fraction"] == pytest.approx(0.01 + 0.15)
    writer.finish_stage()
    writer.start_stage(Stage.ENCODE, 1.0)
    writer.advance_stage(0.5, "30 fps")
    assert json.loads(path.read_text())["fraction"] == pytest.approx(0.31 + 0.32)
    writer.finish_file("compressed", "70% smaller", 1)
    done = json.loads(path.read_text())
    assert done["fraction"] == 1.0
    assert done["last_result"] == "compressed: 70% smaller"


def test_run_batch_processes_newest_first_and_resumes(cfg: AutoConfig) -> None:
    """Pending episodes run in reverse order and a rerun skips finished ones."""
    seen: list[str] = []

    def fake(src: Path, dst: Path, options: Options, reporter: Any) -> Result:
        seen.append(src.name)
        reporter.start_file(src.name, 1)
        reporter.finish_file("compressed", "ok", 1)
        return Result(src, dst, Status.COMPRESSED, "", 10, 3, 24, 95.5)

    results = run_batch(cfg, Options(), compress=fake, launch_ui=False)
    assert seen == ["01 Episode 3.mp4", "02 Episode 2.mp4", "01 Episode 1.mp4"]
    assert len(results) == 3
    state = json.loads(cfg.state_path.read_text())
    assert (state["state"], state["completed"], state["total"]) == ("complete", 3, 3)
    assert run_batch(cfg, Options(), compress=fake, launch_ui=False) == []


def test_run_batch_cancel_marks_state_and_keeps_progress(cfg: AutoConfig) -> None:
    """A SystemExit mid-run (SIGTERM) is recorded as cancelled; finished work stays."""
    calls = 0

    def fake(src: Path, dst: Path, options: Options, reporter: Any) -> Result:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise SystemExit(143)
        return Result(src, dst, Status.COMPRESSED, "", 10, 3)

    with pytest.raises(SystemExit):
        run_batch(cfg, Options(), compress=fake, launch_ui=False)
    state = json.loads(cfg.state_path.read_text())
    assert state["state"] == "cancelled"
    assert state["completed"] == 1
    assert len(Ledger(cfg.ledger_path).entries) == 1


def test_run_batch_refuses_second_instance(cfg: AutoConfig) -> None:
    """A held lock makes run_batch raise instead of encoding twice."""
    with run_lock(cfg.lock_path), pytest.raises(AlreadyRunningError):
        run_batch(cfg, Options(), compress=lambda *a, **k: None, launch_ui=False)  # type: ignore[arg-type,return-value]


def test_idle_and_memory_probes_parse_system_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """ioreg/sysctl output is parsed; junk falls back to safe values."""

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        out = '    | |   "HIDIdleTime" = 1500000000000\n' if "ioreg" in cmd[0] else "49\n"
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(auto.subprocess, "run", fake_run)
    assert auto.idle_seconds() == pytest.approx(1500.0)
    assert auto.free_memory_percent() == 49
    monkeypatch.setattr(
        auto.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 0, "", "")
    )
    assert auto.idle_seconds() == 0.0
    assert auto.free_memory_percent() == 0


def test_cli_tick_gate_snooze_and_status(cfg: AutoConfig, monkeypatch: pytest.MonkeyPatch) -> None:
    """tick records the clock on first run, honours snooze, and snooze/status commands work."""
    base = [
        "--source", str(cfg.source), "--dest", str(cfg.dest), "--app-dir", str(cfg.app_dir),
    ]  # fmt: skip
    started: list[bool] = []
    monkeypatch.setattr(auto, "_run", lambda obj: started.append(True))
    monkeypatch.setattr(auto, "idle_seconds", lambda: 5.0)
    monkeypatch.setattr(auto, "free_memory_percent", lambda: 90)
    runner = CliRunner()

    assert runner.invoke(auto.app, [*base, "tick"]).exit_code == 0
    assert not started  # first tick only starts the clock
    assert cfg.last_start_path.exists()

    os.utime(cfg.last_start_path, None)
    cfg.last_start_path.write_text(str(time.time() - 3600))
    assert runner.invoke(auto.app, [*base, "tick"]).exit_code == 0
    assert started == [True]

    assert runner.invoke(auto.app, [*base, "snooze", "--hours", "1"]).exit_code == 0
    assert snoozed(cfg, time.time())
    started.clear()
    assert runner.invoke(auto.app, [*base, "tick"]).exit_code == 0
    assert not started  # snoozed
    assert runner.invoke(auto.app, [*base, "snooze", "--hours", "0"]).exit_code == 0
    assert not snoozed(cfg, time.time())

    assert "no state yet" in runner.invoke(auto.app, [*base, "status"]).output


def test_run_batch_refuses_to_start_while_a_manual_compression_runs(cfg: AutoConfig) -> None:
    """A compress-vid run holding the compression lock keeps the batch from starting."""
    import threading

    errors: list[BaseException] = []

    def attempt() -> None:
        try:
            run_batch(cfg, Options(), compress=lambda *a, **k: None, launch_ui=False)  # type: ignore[arg-type,return-value]
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    with compression_lock():
        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()
    assert len(errors) == 1 and isinstance(errors[0], AlreadyRunningError)


def test_run_batch_compresses_one_episode_at_a_time_under_the_lock(cfg: AutoConfig) -> None:
    """Every episode is compressed while the batch holds the lock, strictly one by one."""
    import threading

    active = 0
    peak = 0
    refused: list[bool] = []

    def probe_lock() -> bool:
        """Whether another thread is refused the lock right now."""
        out: list[bool] = []

        def attempt() -> None:
            try:
                with compression_lock():
                    out.append(False)
            except Exception:  # noqa: BLE001
                out.append(True)

        t = threading.Thread(target=attempt)
        t.start()
        t.join()
        return out[0]

    def fake(src: Path, dst: Path, options: Options, reporter: Any) -> Result:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        refused.append(probe_lock())
        active -= 1
        return Result(src, dst, Status.COMPRESSED, "", 10, 3)

    run_batch(cfg, Options(), compress=fake, launch_ui=False)
    assert peak == 1
    assert refused == [True, True, True]


def test_run_batch_passes_prune_root_and_cleans_up_when_everything_is_done(
    cfg: AutoConfig,
) -> None:
    """Episodes are told to prune the output tree; a finished batch leaves no debris."""
    from compress_vid.resume import resume_dir

    seen: list[Path | None] = []
    debris = cfg.dest / "Season 1" / "01 Episode 1.mp4"
    resume_dir(debris).mkdir(parents=True)
    (resume_dir(debris) / "chunk0000.mp4").write_bytes(b"x")
    (cfg.dest / "Season 1" / "x.partial.mp4").write_bytes(b"x")

    def fake(src: Path, dst: Path, options: Options, reporter: Any) -> Result:
        seen.append(options.prune_root)
        return Result(src, dst, Status.COMPRESSED, "", 10, 3)

    run_batch(cfg, Options(), compress=fake, launch_ui=False)
    assert seen == [cfg.dest] * 3
    assert not resume_dir(debris).exists()
    assert not (cfg.dest / "Season 1" / "x.partial.mp4").exists()


def test_run_batch_keeps_only_the_last_failed_episodes_progress(cfg: AutoConfig) -> None:
    """A failed final episode keeps its saved progress for the retry; nothing else does."""
    from compress_vid.resume import resume_dir

    def fake(src: Path, dst: Path, options: Options, reporter: Any) -> Result:
        resume_dir(dst).mkdir(parents=True, exist_ok=True)
        (resume_dir(dst) / "chunk0000.mp4").write_bytes(b"x")
        failed = src.name == "01 Episode 1.mp4"  # the last episode of the run
        return Result(src, dst, Status.FAILED if failed else Status.COMPRESSED, "boom", 10, 0)

    run_batch(cfg, Options(), compress=fake, launch_ui=False)
    left = sorted(p.name for p in cfg.dest.rglob(".*.resume"))
    assert left == [".01 Episode 1.mp4.resume"]
