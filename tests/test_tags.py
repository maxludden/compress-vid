"""Tests for compress_vid.tags."""

import shutil
from pathlib import Path

from mutagen.mp4 import MP4

from compress_vid.tags import copy_tags, read_tags

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_copy_tags_is_exact(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "copy.mp4"
    shutil.copy(sample_mp4, dst)
    mp4 = MP4(dst)
    assert mp4.tags is not None
    mp4.tags.clear()  # simulate ffmpeg dropping everything
    mp4.tags["©nam"] = ["wrong"]
    mp4.save()

    copy_tags(sample_mp4, dst)

    assert read_tags(dst) == read_tags(sample_mp4)
    tags = read_tags(dst)
    assert tags["©nam"] == ["Sample Episode"]
    assert tags["covr"][0][0] == "cover"
    assert "----:com.apple.iTunes:iTunEXTC" in tags
