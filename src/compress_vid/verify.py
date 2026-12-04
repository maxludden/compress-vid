"""Post-encode acceptance checks.

A compressed file is only accepted if everything that must stay identical really
did: same audio/subtitle streams with bit-exact payloads, same chapters, same
tags and artwork, the same number of video frames, and a clean full decode.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from compress_vid.probe import MediaInfo, find_tool, probe
from compress_vid.tags import read_tags

#: Allowed duration drift between original and output, in seconds.
DURATION_TOLERANCE = 1.0


@dataclass(frozen=True, slots=True)
class Check:
    """Result of a single verification check."""

    name: str
    ok: bool
    detail: str = ""


@dataclass(slots=True)
class VerifyReport:
    """All check results for one original/output pair."""

    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether every check passed."""
        return all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[Check]:
        """The checks that failed."""
        return [c for c in self.checks if not c.ok]


def _stream_md5(path: Path, specifier: str) -> str:
    """MD5 of the packet payloads of one stream (``-c copy``), e.g. ``specifier="a:0"``."""
    proc = subprocess.run(
        [
            find_tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            f"0:{specifier}",
            "-c",
            "copy",
            "-f",
            "md5",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() or f"error: {proc.stderr.strip()}"


def video_frames(path: Path) -> int:
    """Number of packets (frames) in the first real video stream, read without decoding."""
    proc = subprocess.run(
        [
            find_tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-count_packets",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def _decode_errors(path: Path) -> str:
    """Fully decode the video stream and return any decoder error output."""
    proc = subprocess.run(
        [
            find_tool("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:V",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stderr.strip() if proc.returncode != 0 or proc.stderr.strip() else ""


#: Names of the checks, in order; used to size progress displays.
CHECK_NAMES = (
    "streams",
    "duration",
    "frames",
    "chapters",
    "tags",
    "audio",
    "subtitles",
    "decode",
)


def verify(
    original: Path,
    output: Path,
    original_info: MediaInfo | None = None,
    output_info: MediaInfo | None = None,
    on_check: Callable[[str], None] | None = None,
) -> VerifyReport:
    """Verify that ``output`` preserves everything except the video encoding.

    Args:
        original: The source file.
        output: The compressed file.
        original_info: Pre-computed probe of ``original`` (probed if omitted).
        output_info: Pre-computed probe of ``output`` (probed if omitted).
        on_check: Optional callback invoked with each check name as it completes.

    Returns:
        A :class:`VerifyReport`; check ``.ok`` for the overall verdict.

    """
    a = original_info or probe(original)
    b = output_info or probe(output)
    report = VerifyReport()

    def add(name: str, ok: bool, detail: str = "") -> None:
        """Record a check and notify the progress callback."""
        report.checks.append(Check(name, ok, "" if ok else detail))
        if on_check:
            on_check(name)

    def signature(info: MediaInfo) -> list[tuple[str, str, str | None]]:
        """Kind, codec and language of each non-video stream, in order."""
        return [
            (s.codec_type, s.codec_name, s.language)
            for s in info.streams
            if s.codec_type in ("audio", "subtitle")
        ]

    add(
        "streams",
        signature(a) == signature(b) and len(a.video_streams) == len(b.video_streams),
        f"original {signature(a)} vs output {signature(b)}",
    )
    drift = abs(a.duration - b.duration)
    add("duration", drift <= DURATION_TOLERANCE, f"duration differs by {drift:.2f}s")
    # Exact frame parity proves chunked encodes were joined without gaps or overlaps.
    frames_a, frames_b = video_frames(original), video_frames(output)
    add("frames", frames_a == frames_b, f"{frames_b} video frames, original has {frames_a}")
    add("chapters", a.chapters == b.chapters, "chapter list differs")
    tags_a, tags_b = read_tags(original, a), read_tags(output, b)
    changed = sorted(k for k in tags_a.keys() | tags_b.keys() if tags_a.get(k) != tags_b.get(k))
    add("tags", not changed, f"tags differ: {', '.join(changed)}")

    for name, kind, specifier in (("audio", "audio", "a"), ("subtitles", "subtitle", "s")):
        count = len([s for s in a.streams if s.codec_type == kind])
        bad = [
            f"{specifier}:{i}"
            for i in range(count)
            if _stream_md5(original, f"{specifier}:{i}") != _stream_md5(output, f"{specifier}:{i}")
        ]
        add(name, not bad, f"payload differs in {', '.join(bad)}")

    errors = _decode_errors(output)
    add("decode", not errors, errors)
    return report
