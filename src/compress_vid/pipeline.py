"""Compress one file end to end: probe, plan, find CRF, encode, tag, verify, commit."""

from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from loguru import logger

from compress_vid.encode import CRF_RANGES, EncodeSettings, encode_file
from compress_vid.plan import Action, make_plan
from compress_vid.probe import probe
from compress_vid.quality import (
    expected_probes,
    make_evaluator,
    sample_windows,
    scratch_dir,
    search_crf,
)
from compress_vid.reporter import NullReporter, ProgressReporter, Stage
from compress_vid.tags import copy_tags
from compress_vid.verify import CHECK_NAMES, verify


class Status(StrEnum):
    """Final disposition of a file."""

    COMPRESSED = "compressed"
    SKIPPED = "skipped"
    KEPT_ORIGINAL = "kept original"
    EXISTS = "exists"
    DRY_RUN = "dry run"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class Options:
    """User-tunable settings for compression.

    Attributes:
        codec: ``"hevc"`` or ``"av1"``.
        preset: Encoder preset.
        crf: Fixed CRF; ``None`` searches for the highest CRF meeting the VMAF gate.
        target_vmaf: Required mean VMAF of the sampled windows.
        vmaf_margin: How far below the target the worst window may fall.
        min_savings: Minimum fractional size reduction; below it the original is kept.
        sample_clips: Number of windows scored during the CRF search.
        sample_seconds: Length of each window.
        vmaf_threads: libvmaf thread count.
        min_bitrate_kbps: Files with video at or below this bitrate are skipped.
        replace: Replace the original in place (it is moved to the Trash, never deleted).
        dry_run: Only report what would happen.

    """

    codec: str = "hevc"
    preset: str = "slow"
    crf: int | None = None
    target_vmaf: float = 95.0
    vmaf_margin: float = 2.0
    min_savings: float = 0.10
    sample_clips: int = 3
    sample_seconds: float = 8.0
    vmaf_threads: int = 4
    min_bitrate_kbps: int = 400
    replace: bool = False
    dry_run: bool = False


@dataclass(frozen=True, slots=True)
class Result:
    """Outcome of compressing one file."""

    source: Path
    output: Path | None
    status: Status
    reason: str = ""
    bytes_before: int = 0
    bytes_after: int = 0
    crf: int | None = None
    vmaf: float | None = None

    @property
    def saved_fraction(self) -> float:
        """Fraction of the original size saved (0 when nothing was written)."""
        if self.status is not Status.COMPRESSED or not self.bytes_before:
            return 0.0
        return 1 - self.bytes_after / self.bytes_before

    def summary(self) -> str:
        """One-line description used in progress output."""
        if self.status is Status.COMPRESSED:
            vmaf = f", VMAF {self.vmaf:.1f}" if self.vmaf is not None else ""
            return f"{self.saved_fraction:.0%} smaller (CRF {self.crf}{vmaf})"
        return self.reason or self.status.value


def partial_path(dst: Path) -> Path:
    """Temporary path an encode is written to before being committed."""
    return dst.with_name(f"{dst.stem}.partial{dst.suffix}")


def _trash(path: Path) -> Path:
    """Move ``path`` to the Trash (or beside itself as ``.orig``); never hard-deletes."""
    trash = Path.home() / ".Trash"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if trash.is_dir():
        target = trash / f"{path.stem} {stamp}{path.suffix}"
    else:
        target = path.with_name(f"{path.name}.orig")
    shutil.move(path, target)  # handles cross-volume moves (e.g. external drives)
    return target


def compress_file(
    src: Path,
    dst: Path,
    options: Options | None = None,
    reporter: ProgressReporter | None = None,
) -> Result:
    """Compress ``src`` into ``dst`` with verified quality and preserved metadata.

    The original is never modified unless ``options.replace`` is set, and then only
    after every verification check passed.

    Args:
        src: Source video.
        dst: Destination path (equal to ``src`` when replacing in place).
        options: Compression settings (defaults used if omitted).
        reporter: Optional progress sink.

    Returns:
        A :class:`Result` describing what happened. Errors are captured as
        ``Status.FAILED`` rather than raised; ``KeyboardInterrupt`` propagates after
        cleanup.

    """
    options = options or Options()
    reporter = reporter or NullReporter()
    size = src.stat().st_size
    reporter.start_file(src.name, size)
    partial = partial_path(dst)
    try:
        result = _compress(src, dst, partial, options, reporter, size)
    except Exception as exc:  # noqa: BLE001 - one bad file must not stop a batch
        logger.opt(exception=True).debug("failed: {}", src)
        result = Result(src, None, Status.FAILED, str(exc), size)
    finally:
        partial.unlink(missing_ok=True)
    logger.info("{}: {} - {}", src.name, result.status.value, result.summary())
    reporter.finish_file(result.status.value, result.summary(), size)
    return result


def _compress(
    src: Path,
    dst: Path,
    partial: Path,
    options: Options,
    reporter: ProgressReporter,
    size: int,
) -> Result:
    """Implementation of :func:`compress_file`; may raise."""
    if dst.exists() and not options.replace:
        return Result(src, dst, Status.EXISTS, "output already exists", size)

    reporter.start_stage(Stage.PROBE, 1)
    info = probe(src)
    plan = make_plan(info, min_bitrate_kbps=options.min_bitrate_kbps)
    reporter.finish_stage()
    if plan.action is not Action.ENCODE:
        return Result(src, None, Status.SKIPPED, plan.reason, size)
    if options.dry_run:
        return Result(src, dst, Status.DRY_RUN, "would compress", size)

    default_crf, lo, hi = CRF_RANGES[options.codec]
    settings = EncodeSettings(options.codec, options.crf or default_crf, options.preset)
    vmaf: float | None = None

    if options.crf is None:
        windows = sample_windows(info.duration, options.sample_clips, options.sample_seconds)
        reporter.start_stage(Stage.SEARCH, expected_probes(lo, hi))
        with scratch_dir() as tmp:
            evaluate = make_evaluator(src, info, settings, windows, Path(tmp), options.vmaf_threads)
            done = 0

            def on_probe(crf: int, score: object) -> None:
                nonlocal done
                done += 1
                mean = getattr(score, "mean", 0.0)
                reporter.advance_stage(done, f"CRF {crf} → VMAF {mean:.1f}")

            found = search_crf(evaluate, lo, hi, options.target_vmaf, options.vmaf_margin, on_probe)
        reporter.finish_stage()
        if found is None:
            return Result(
                src,
                None,
                Status.KEPT_ORIGINAL,
                f"no CRF reached VMAF {options.target_vmaf:g}",
                size,
            )
        settings = settings.with_crf(found.crf)
        vmaf = found.score.mean

    reporter.start_stage(Stage.ENCODE, 1.0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    encode_file(src, partial, info, settings, lambda f, d: reporter.advance_stage(f, d))
    reporter.finish_stage()

    reporter.start_stage(Stage.TAGS, 1)
    copy_tags(src, partial)
    reporter.finish_stage()

    reporter.start_stage(Stage.VERIFY, len(CHECK_NAMES))
    checked = 0

    def on_check(name: str) -> None:
        nonlocal checked
        checked += 1
        reporter.advance_stage(checked, name)

    report = verify(src, partial, info, None, on_check)
    reporter.finish_stage()
    if not report.ok:
        failed = "; ".join(f"{c.name}: {c.detail}" for c in report.failures)
        return Result(src, None, Status.FAILED, f"verification failed - {failed}", size)

    after = partial.stat().st_size
    if after > size * (1 - options.min_savings):
        return Result(
            src,
            None,
            Status.KEPT_ORIGINAL,
            f"only {1 - after / size:.0%} smaller (need {options.min_savings:.0%})",
            size,
            after,
            settings.crf,
            vmaf,
        )

    stat = src.stat()
    os.utime(partial, ns=(stat.st_atime_ns, stat.st_mtime_ns))  # keep the modified date
    if options.replace:
        _trash(src)
    os.replace(partial, dst)
    return Result(src, dst, Status.COMPRESSED, "", size, after, settings.crf, vmaf)
