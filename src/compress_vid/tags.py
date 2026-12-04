"""Preserve container metadata (iTunes atoms, cover art, MKV tags) across a re-encode.

ffmpeg only carries over part of an MP4's iTunes atom set and drops cover art when
the picture is mapped out with the video. For MP4-family files every atom is
therefore copied exactly with mutagen after encoding, so title, show, season and
episode numbers, description, rating, cast, HD flag and artwork survive untouched.
Matroska keeps its tags through ffmpeg's ``-map_metadata`` and attachment mapping.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm

from compress_vid.plan import MP4_SUFFIXES
from compress_vid.probe import MediaInfo

#: Atoms/keys that legitimately differ after re-encoding (the muxer writes its own).
VOLATILE_KEYS = frozenset({"©too", "encoder", "major_brand", "minor_version", "compatible_brands"})


def is_mp4_family(path: Path) -> bool:
    """Whether ``path`` uses an MP4-style container (``.mp4``, ``.m4v``, ``.mov``)."""
    return path.suffix.lower() in MP4_SUFFIXES


def copy_tags(src: Path, dst: Path) -> None:
    """Make the tags of ``dst`` an exact copy of those of ``src``.

    A no-op for non-MP4 containers (Matroska tags travel through ffmpeg itself).

    Args:
        src: Original file whose tags are copied.
        dst: Re-encoded file that receives them.

    """
    if not (is_mp4_family(src) and is_mp4_family(dst)):
        return
    source = MP4(src)
    if source.tags is None:
        return
    target = MP4(dst)
    if target.tags is None:
        target.add_tags()
    assert target.tags is not None  # add_tags() guarantees this; narrows the type
    target.tags.clear()  # discard ffmpeg's partial tag set before copying ours
    for key, value in source.tags.items():
        target.tags[key] = value
    target.save()


def _normalise(value: Any) -> Any:
    """Turn mutagen tag values into plain comparable objects."""
    if isinstance(value, list):
        return [_normalise(v) for v in value]
    if isinstance(value, MP4Cover):
        return ("cover", int(value.imageformat), bytes(value))
    if isinstance(value, MP4FreeForm):
        return ("freeform", int(value.dataformat), bytes(value))
    return value


def read_tags(path: Path, info: MediaInfo | None = None) -> dict[str, Any]:
    """Read comparable tags from a file, excluding muxer-specific keys.

    Args:
        path: File to read.
        info: Probe result for ``path``; required for non-MP4 containers.

    Returns:
        A mapping of tag key to normalised value(s), including cover art bytes.

    """
    if is_mp4_family(path):
        tags = MP4(path).tags
        if tags is None:
            return {}
        return {k: _normalise(v) for k, v in tags.items() if k not in VOLATILE_KEYS}
    if info is None:
        raise ValueError("`info` is required to read tags from non-MP4 containers")
    skip = VOLATILE_KEYS | {"duration", "bps", "number_of_frames", "number_of_bytes"}
    return {k: v for k, v in info.format_tags.items() if k.lower() not in skip}
