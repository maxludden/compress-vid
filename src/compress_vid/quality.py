"""Measure perceptual quality with VMAF and search for the highest safe CRF.

Instead of scoring a whole encode for every candidate CRF, a few short windows of
the source are encoded and compared against the matching source frames. The CRF
search then bisects for the highest value whose windows still clear the gate.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from compress_vid.encode import EncodeSettings, build_command, output_pix_fmt, run_ffmpeg
from compress_vid.probe import MediaInfo, find_tool

_VMAF_RE = re.compile(r"VMAF score:\s*([0-9.]+)")


class QualityError(RuntimeError):
    """Raised when a VMAF measurement fails."""


@dataclass(frozen=True, slots=True)
class ClipScore:
    """VMAF score of one sampled window."""

    start: float
    duration: float
    vmaf: float


@dataclass(frozen=True, slots=True)
class QualityScore:
    """VMAF scores of all sampled windows for one CRF."""

    clips: tuple[ClipScore, ...]

    @property
    def mean(self) -> float:
        """Mean VMAF over all windows."""
        return sum(c.vmaf for c in self.clips) / len(self.clips)

    @property
    def minimum(self) -> float:
        """Worst window's VMAF."""
        return min(c.vmaf for c in self.clips)

    def passes(self, target: float, margin: float) -> bool:
        """Whether the score clears the gate.

        Args:
            target: Required mean VMAF.
            margin: How far below ``target`` the worst window may fall.

        """
        return self.mean >= target and self.minimum >= target - margin


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Outcome of a successful CRF search."""

    crf: int
    score: QualityScore
    probes: int


Evaluator = Callable[[int], QualityScore]
ProbeCallback = Callable[[int, QualityScore], None]


def expected_probes(lo: int, hi: int) -> int:
    """Upper bound on the evaluations a bisection over ``lo..hi`` needs."""
    return (hi - lo + 1).bit_length()


def sample_windows(duration: float, count: int, length: float) -> list[tuple[float, float]]:
    """Choose evenly spread sample windows.

    Args:
        duration: Total media duration in seconds.
        count: Number of windows wanted.
        length: Length of each window in seconds.

    Returns:
        ``(start, length)`` pairs. Short media yields one window covering it all.

    """
    if duration <= length * count:
        return [(0.0, duration)]
    windows = []
    for i in range(count):
        centre = duration * (i + 1) / (count + 1)
        start = min(max(centre - length / 2, 0.0), duration - length)
        windows.append((start, length))
    return windows


def search_crf(
    evaluate: Evaluator,
    lo: int,
    hi: int,
    target: float,
    margin: float,
    on_probe: ProbeCallback | None = None,
) -> SearchResult | None:
    """Bisect for the highest CRF in ``lo..hi`` that passes the quality gate.

    Quality is assumed to fall as CRF rises; if it does not, the best passing CRF
    actually evaluated is still returned.

    Args:
        evaluate: Function scoring a CRF.
        lo: Lowest CRF to consider (highest quality).
        hi: Highest CRF to consider.
        target: Required mean VMAF.
        margin: Allowed shortfall of the worst window.
        on_probe: Optional callback invoked after each evaluation.

    Returns:
        The best passing CRF, or ``None`` if even ``lo`` fails.

    """
    best: SearchResult | None = None
    probes = 0
    left, right = lo, hi
    while left <= right:
        mid = (left + right) // 2
        score = evaluate(mid)
        probes += 1
        if on_probe:
            on_probe(mid, score)
        if score.passes(target, margin):
            if best is None or mid > best.crf:
                best = SearchResult(mid, score, probes)
            left = mid + 1
        else:
            right = mid - 1
    if best is not None:
        best = SearchResult(best.crf, best.score, probes)
    return best


def measure_vmaf(ref: Path, dist: Path, pix_fmt: str, threads: int = 4) -> float:
    """Compute the mean VMAF of ``dist`` against ``ref``.

    Both files must be clips of the same frames in the same container type (so their
    timestamps round identically); see :func:`extract_reference`.

    Args:
        ref: Lossless reference clip.
        dist: Encoded clip.
        pix_fmt: Common pixel format both inputs are converted to for scoring.
        threads: libvmaf thread count.

    Returns:
        The pooled mean VMAF score (0-100).

    Raises:
        QualityError: If ffmpeg fails or reports no score.

    """
    graph = (
        f"[0:v:0]setpts=PTS-STARTPTS,format={pix_fmt}[d];"
        f"[1:v:0]setpts=PTS-STARTPTS,format={pix_fmt}[r];"
        f"[d][r]libvmaf=n_threads={threads}"
    )
    proc = subprocess.run(
        [
            find_tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-i",
            str(dist),
            "-i",
            str(ref),
            "-lavfi",
            graph,
            "-an",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    match = _VMAF_RE.search(proc.stderr)
    if proc.returncode != 0 or match is None:
        raise QualityError(f"VMAF failed: {proc.stderr.strip().splitlines()[-3:]}")
    return float(match.group(1))


def extract_reference(src: Path, dst: Path, start: float, duration: float) -> None:
    """Decode a window of ``src`` into a lossless (FFV1) Matroska reference clip.

    Scoring against a clip cut once, rather than re-seeking the source for every
    comparison, guarantees frame-for-frame alignment with the encoded clips.

    Args:
        src: Source file.
        dst: Output ``.mkv`` path.
        start: Window start in seconds.
        duration: Window length in seconds.

    Raises:
        QualityError: If ffmpeg fails.

    """
    proc = subprocess.run(
        [
            find_tool("ffmpeg"),
            "-hide_banner",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(src),
            "-map",
            "0:V:0",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "ffv1",
            "-fps_mode",
            "passthrough",
            str(dst),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise QualityError(f"could not cut reference clip: {proc.stderr.strip()}")


def make_evaluator(
    src: Path,
    info: MediaInfo,
    base: EncodeSettings,
    windows: list[tuple[float, float]],
    workdir: Path,
    threads: int = 4,
) -> Evaluator:
    """Create a function that scores a CRF by encoding and measuring sample windows.

    Args:
        src: Source file.
        info: Probe result for ``src``.
        base: Encoder settings; only the CRF is varied.
        windows: Sample windows from :func:`sample_windows`.
        workdir: Scratch directory for the temporary clips.
        threads: libvmaf thread count.

    Returns:
        An :data:`Evaluator`; results are memoised per CRF. Reference clips are written
        into ``workdir`` and reused across CRFs.

    """
    video = info.primary_video
    if video is None:
        raise ValueError("no video stream")
    pix_fmt = output_pix_fmt(video)
    memo: dict[int, QualityScore] = {}
    refs: dict[int, Path] = {}  # lossless reference clip per window, cut once

    def evaluate(crf: int) -> QualityScore:
        """Score ``crf`` (cached)."""
        if crf in memo:
            return memo[crf]
        settings = base.with_crf(crf)
        scores: list[ClipScore] = []
        for i, (start, length) in enumerate(windows):
            if i not in refs:
                refs[i] = workdir / f"ref{i}.mkv"
                extract_reference(src, refs[i], start, length)
            clip_path = workdir / f"clip{i}_crf{crf}.mkv"
            try:
                run_ffmpeg(
                    build_command(src, clip_path, info, settings, clip=(start, length)), length
                )
                vmaf = measure_vmaf(refs[i], clip_path, pix_fmt, threads)
            finally:
                clip_path.unlink(missing_ok=True)
            scores.append(ClipScore(start, length, vmaf))
        memo[crf] = QualityScore(tuple(scores))
        return memo[crf]

    return evaluate


def scratch_dir() -> tempfile.TemporaryDirectory[str]:
    """Create a scratch directory for sample clips (removed on exit)."""
    return tempfile.TemporaryDirectory(prefix="compress-vid-")
