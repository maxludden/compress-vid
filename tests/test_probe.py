"""Tests for compress_vid.probe."""

from pathlib import Path

import pytest

from compress_vid.probe import ProbeError, parse_probe, probe

from .conftest import requires_ffmpeg

CANNED = {
    "format": {
        "format_name": "mov,mp4",
        "duration": "10.0",
        "size": "1000",
        "bit_rate": "800",
        "tags": {"title": "T"},
    },
    "streams": [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "pix_fmt": "yuv420p10le",
            "color_transfer": "smpte2084",
            "disposition": {},
        },
        {
            "index": 1,
            "codec_type": "video",
            "codec_name": "mjpeg",
            "disposition": {"attached_pic": 1},
        },
        {
            "index": 2,
            "codec_type": "audio",
            "codec_name": "aac",
            "channels": 2,
            "tags": {"language": "eng"},
        },
    ],
    "chapters": [{"start_time": "0.0", "end_time": "5.0", "tags": {"title": "A"}}],
}


def test_parse_canned_json() -> None:
    info = parse_probe(CANNED, Path("x.mp4"))
    assert [s.codec_name for s in info.video_streams] == ["h264"]  # cover art excluded
    assert info.primary_video is not None
    assert info.primary_video.is_hdr
    assert info.primary_video.bit_depth == 10
    assert info.primary_video.chroma == "420"
    assert info.audio_streams[0].language == "eng"
    assert info.chapters[0].title == "A"
    assert info.format_tags == {"title": "T"}


@requires_ffmpeg
def test_probe_real_file(sample_mp4: Path) -> None:
    info = probe(sample_mp4)
    assert info.primary_video is not None
    assert info.primary_video.codec_name == "h264"
    assert len(info.audio_streams) == 1
    assert len(info.subtitle_streams) == 1
    assert len(info.chapters) == 2


def test_probe_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ProbeError):
        probe(tmp_path / "nope.mp4")
