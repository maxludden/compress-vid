"""Decide whether (and how) a file can be compressed."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from compress_vid.probe import MediaInfo

#: Container suffixes handled by the MP4 atom/tag machinery.
MP4_SUFFIXES = frozenset({".mp4", ".m4v", ".mov"})
#: All container suffixes the tool will touch.
SUPPORTED_SUFFIXES = MP4_SUFFIXES | {".mkv"}
#: Video codecs that are already as efficient as (or better than) the targets.
EFFICIENT_CODECS = frozenset({"hevc", "av1", "vp9"})
#: Stream codecs that can be copied into an MP4-family container.
MP4_AUDIO = frozenset({"aac", "ac3", "eac3", "mp3", "alac", "opus", "flac"})
MP4_SUBTITLES = frozenset({"mov_text", "tx3g"})


class Action(StrEnum):
    """What to do with a file."""

    ENCODE = "encode"
    SKIP = "skip"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True, slots=True)
class Plan:
    """The decision for one file, with a human-readable reason."""

    action: Action
    reason: str = ""


def make_plan(info: MediaInfo, *, min_bitrate_kbps: int = 400) -> Plan:
    """Decide what to do with a probed file.

    Args:
        info: Probed media description.
        min_bitrate_kbps: Video bitrates at or below this are considered already
            small enough that re-encoding would only risk quality.

    Returns:
        A :class:`Plan` whose ``action`` is ``ENCODE``, ``SKIP`` or ``UNSUPPORTED``.

    """
    suffix = info.path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        return Plan(Action.UNSUPPORTED, f"container {suffix or '(none)'} is not supported")

    video = info.primary_video
    if video is None:
        return Plan(Action.UNSUPPORTED, "no video stream")
    if video.dolby_vision:
        return Plan(Action.UNSUPPORTED, "Dolby Vision cannot be preserved by re-encoding")
    if video.codec_name in EFFICIENT_CODECS:
        return Plan(Action.SKIP, f"video is already {video.codec_name}")

    bitrate = video.bit_rate or info.bit_rate
    if bitrate is not None and bitrate / 1000 <= min_bitrate_kbps:
        return Plan(Action.SKIP, f"video bitrate {bitrate // 1000} kbps is already low")

    if suffix in MP4_SUFFIXES:
        for audio in info.audio_streams:
            if audio.codec_name not in MP4_AUDIO:
                return Plan(
                    Action.UNSUPPORTED,
                    f"audio codec {audio.codec_name} cannot be copied into {suffix}",
                )
        for sub in info.subtitle_streams:
            if sub.codec_name not in MP4_SUBTITLES:
                return Plan(
                    Action.UNSUPPORTED,
                    f"subtitle codec {sub.codec_name} cannot be copied into {suffix}",
                )
    return Plan(Action.ENCODE)
