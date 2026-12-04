"""Typed wrapper around ``ffprobe``.

Everything the rest of the package needs to know about a media file (streams,
chapters, container tags, colour information) is read once here and exposed as
immutable dataclasses.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HDR_TRANSFERS = frozenset({"smpte2084", "arib-std-b67"})


class ToolNotFoundError(RuntimeError):
    """Raised when ``ffmpeg`` or ``ffprobe`` cannot be found on ``PATH``."""


class ProbeError(RuntimeError):
    """Raised when ``ffprobe`` fails or returns unusable output."""


def find_tool(name: str) -> str:
    """Return the absolute path of an executable on ``PATH``.

    Args:
        name: Executable name, e.g. ``"ffmpeg"``.

    Returns:
        The resolved path.

    Raises:
        ToolNotFoundError: If the executable is not installed.

    """
    path = shutil.which(name)
    if path is None:
        raise ToolNotFoundError(f"`{name}` was not found on PATH; install FFmpeg first")
    return path


def _to_int(value: Any) -> int | None:
    """Convert an ffprobe value to ``int``, returning ``None`` if it is not numeric."""
    try:
        return int(value)
    except TypeError, ValueError:
        return None


def _to_float(value: Any) -> float | None:
    """Convert an ffprobe value to ``float``, returning ``None`` if it is not numeric."""
    try:
        return float(value)
    except TypeError, ValueError:
        return None


@dataclass(frozen=True, slots=True)
class StreamInfo:
    """One stream of a media file as reported by ffprobe."""

    index: int
    codec_type: str
    codec_name: str
    bit_rate: int | None = None
    width: int | None = None
    height: int | None = None
    pix_fmt: str | None = None
    bits_per_raw_sample: int | None = None
    color_range: str | None = None
    color_space: str | None = None
    color_transfer: str | None = None
    color_primaries: str | None = None
    language: str | None = None
    channels: int | None = None
    attached_pic: bool = False
    dolby_vision: bool = False

    @property
    def is_video(self) -> bool:
        """Whether this is a real video stream (cover-art pictures excluded)."""
        return self.codec_type == "video" and not self.attached_pic

    @property
    def bit_depth(self) -> int:
        """Bit depth of the video samples (8 when unknown)."""
        if self.bits_per_raw_sample:
            return self.bits_per_raw_sample
        if self.pix_fmt:
            for depth in (16, 14, 12, 10, 9):
                if f"p{depth}" in self.pix_fmt or self.pix_fmt.endswith(f"{depth}le"):
                    return depth
        return 8

    @property
    def chroma(self) -> str:
        """Chroma subsampling of the video as ``"420"``, ``"422"`` or ``"444"``."""
        fmt = self.pix_fmt or ""
        if "444" in fmt or fmt.startswith(("gbr", "rgb", "bgr")):
            return "444"
        if "422" in fmt:
            return "422"
        return "420"

    @property
    def is_hdr(self) -> bool:
        """Whether the stream uses an HDR transfer function (PQ or HLG)."""
        return (self.color_transfer or "") in HDR_TRANSFERS


@dataclass(frozen=True, slots=True)
class Chapter:
    """A chapter marker."""

    start: float
    end: float
    title: str


@dataclass(frozen=True, slots=True)
class MediaInfo:
    """Everything known about a media file."""

    path: Path
    format_name: str
    duration: float
    size: int
    bit_rate: int | None
    streams: tuple[StreamInfo, ...]
    chapters: tuple[Chapter, ...] = ()
    format_tags: dict[str, str] = field(default_factory=dict)

    @property
    def video_streams(self) -> tuple[StreamInfo, ...]:
        """All real video streams."""
        return tuple(s for s in self.streams if s.is_video)

    @property
    def audio_streams(self) -> tuple[StreamInfo, ...]:
        """All audio streams."""
        return tuple(s for s in self.streams if s.codec_type == "audio")

    @property
    def subtitle_streams(self) -> tuple[StreamInfo, ...]:
        """All subtitle streams."""
        return tuple(s for s in self.streams if s.codec_type == "subtitle")

    @property
    def primary_video(self) -> StreamInfo | None:
        """The first real video stream, if any."""
        return self.video_streams[0] if self.video_streams else None


def _parse_stream(raw: dict[str, Any]) -> StreamInfo:
    """Build a :class:`StreamInfo` from one ffprobe stream object."""
    disposition = raw.get("disposition") or {}
    side_data = raw.get("side_data_list") or []
    dovi = any("dovi" in str(item.get("side_data_type", "")).lower() for item in side_data)
    return StreamInfo(
        index=int(raw["index"]),
        codec_type=str(raw.get("codec_type", "")),
        codec_name=str(raw.get("codec_name", "")),
        bit_rate=_to_int(raw.get("bit_rate")),
        width=_to_int(raw.get("width")),
        height=_to_int(raw.get("height")),
        pix_fmt=raw.get("pix_fmt"),
        bits_per_raw_sample=_to_int(raw.get("bits_per_raw_sample")),
        color_range=raw.get("color_range"),
        color_space=raw.get("color_space"),
        color_transfer=raw.get("color_transfer"),
        color_primaries=raw.get("color_primaries"),
        language=(raw.get("tags") or {}).get("language"),
        channels=_to_int(raw.get("channels")),
        attached_pic=bool(disposition.get("attached_pic")),
        dolby_vision=dovi,
    )


def parse_probe(data: dict[str, Any], path: Path) -> MediaInfo:
    """Convert ffprobe's JSON output into a :class:`MediaInfo`.

    Args:
        data: Decoded ``ffprobe -of json`` output.
        path: The probed file (used for the ``path`` attribute and as a size fallback).

    Returns:
        The parsed media description.

    """
    fmt = data.get("format") or {}
    chapters = tuple(
        Chapter(
            start=_to_float(c.get("start_time")) or 0.0,
            end=_to_float(c.get("end_time")) or 0.0,
            title=str((c.get("tags") or {}).get("title", "")),
        )
        for c in data.get("chapters") or []
    )
    return MediaInfo(
        path=path,
        format_name=str(fmt.get("format_name", "")),
        duration=_to_float(fmt.get("duration")) or 0.0,
        size=_to_int(fmt.get("size")) or path.stat().st_size,
        bit_rate=_to_int(fmt.get("bit_rate")),
        streams=tuple(_parse_stream(s) for s in data.get("streams") or []),
        chapters=chapters,
        format_tags={str(k): str(v) for k, v in (fmt.get("tags") or {}).items()},
    )


def probe(path: Path) -> MediaInfo:
    """Probe a media file with ``ffprobe``.

    Args:
        path: File to inspect.

    Returns:
        The parsed media description.

    Raises:
        ProbeError: If ffprobe fails or the file has no streams.

    """
    proc = subprocess.run(
        [
            find_tool("ffprobe"),
            "-v",
            "error",
            "-of",
            "json",
            "-show_format",
            "-show_streams",
            "-show_chapters",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise ProbeError(f"ffprobe failed for {path}: {proc.stderr.strip()}")
    try:
        info = parse_probe(json.loads(proc.stdout), path)
    except (json.JSONDecodeError, KeyError) as exc:
        raise ProbeError(f"could not parse ffprobe output for {path}: {exc}") from exc
    if not info.streams:
        raise ProbeError(f"{path} contains no streams")
    return info
