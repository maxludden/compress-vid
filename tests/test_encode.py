"""Tests for compress_vid.encode."""

from pathlib import Path

from compress_vid.encode import EncodeSettings, build_command, output_pix_fmt
from compress_vid.probe import MediaInfo, StreamInfo


def _info(**video: object) -> MediaInfo:
    v = StreamInfo(0, "video", "h264", pix_fmt="yuv420p", **video)  # type: ignore[arg-type]
    return MediaInfo(Path("in.mp4"), "mp4", 10.0, 100, None, (v, StreamInfo(1, "audio", "aac")))


def test_full_command_copies_everything_but_video() -> None:
    cmd = build_command(Path("in.mp4"), Path("out.mp4"), _info(), EncodeSettings())
    joined = " ".join(cmd)
    assert "-map 0:V" in joined and "-map 0:a?" in joined and "-map 0:s?" in joined
    assert "-c:a copy" in joined and "-c:s copy" in joined
    assert "-map_metadata 0" in joined and "-map_chapters 0" in joined
    assert "-tag:v hvc1" in joined and "+faststart" in joined
    assert "-pix_fmt yuv420p10le" in joined and "-crf 18" in joined


def test_mkv_has_no_hvc1_but_maps_attachments() -> None:
    cmd = build_command(Path("in.mkv"), Path("out.mkv"), _info(), EncodeSettings())
    assert "hvc1" not in cmd and "0:t?" in cmd


def test_clip_command_drops_other_streams() -> None:
    cmd = build_command(Path("in.mp4"), Path("c.mkv"), _info(), EncodeSettings(), clip=(5.0, 8.0))
    assert "-an" in cmd and "-sn" in cmd and "-map_metadata" not in cmd
    assert cmd[cmd.index("-ss") + 1] == "5.000"


def test_colour_description_is_passed_through() -> None:
    info = _info(
        color_primaries="bt709", color_transfer="bt709", color_space="bt709", color_range="tv"
    )
    cmd = build_command(Path("in.mp4"), Path("out.mp4"), info, EncodeSettings())
    assert cmd[cmd.index("-color_primaries") + 1] == "bt709"
    assert cmd[cmd.index("-color_range") + 1] == "tv"


def test_pix_fmt_follows_chroma() -> None:
    assert output_pix_fmt(StreamInfo(0, "video", "h264", pix_fmt="yuv444p")) == "yuv444p10le"
    assert output_pix_fmt(StreamInfo(0, "video", "h264", pix_fmt="yuv420p")) == "yuv420p10le"


def test_av1_uses_svtav1() -> None:
    cmd = build_command(Path("in.mp4"), Path("o.mp4"), _info(), EncodeSettings("av1", 28, "slow"))
    assert "libsvtav1" in cmd and cmd[cmd.index("-preset") + 1] == "4"
