"""Tests for compress_vid.plan."""

from pathlib import Path

from compress_vid.plan import Action, make_plan
from compress_vid.probe import MediaInfo, StreamInfo


def _info(
    suffix: str = ".mp4",
    vcodec: str = "h264",
    vbr: int = 3_000_000,
    extra: tuple[StreamInfo, ...] = (),
    dovi: bool = False,
) -> MediaInfo:
    video = StreamInfo(0, "video", vcodec, bit_rate=vbr, dolby_vision=dovi)
    audio = StreamInfo(1, "audio", "aac")
    return MediaInfo(Path(f"x{suffix}"), "mp4", 10.0, 100, None, (video, audio, *extra))


def test_encode_h264() -> None:
    assert make_plan(_info()).action is Action.ENCODE


def test_skip_already_hevc() -> None:
    plan = make_plan(_info(vcodec="hevc"))
    assert plan.action is Action.SKIP and "hevc" in plan.reason


def test_skip_low_bitrate() -> None:
    assert make_plan(_info(vbr=300_000)).action is Action.SKIP


def test_unsupported_container() -> None:
    assert make_plan(_info(suffix=".avi")).action is Action.UNSUPPORTED


def test_unsupported_subtitle_in_mp4_but_fine_in_mkv() -> None:
    srt = StreamInfo(2, "subtitle", "subrip")
    assert make_plan(_info(extra=(srt,))).action is Action.UNSUPPORTED
    assert make_plan(_info(suffix=".mkv", extra=(srt,))).action is Action.ENCODE


def test_dolby_vision_unsupported() -> None:
    assert make_plan(_info(dovi=True)).action is Action.UNSUPPORTED
