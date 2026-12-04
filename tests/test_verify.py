"""Tests for compress_vid.verify."""

import shutil
import subprocess
from pathlib import Path

from mutagen.mp4 import MP4

from compress_vid.verify import verify

from .conftest import requires_ffmpeg


@requires_ffmpeg
def test_identical_copy_passes(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "same.mp4"
    shutil.copy(sample_mp4, dst)
    assert verify(sample_mp4, dst).ok


@requires_ffmpeg
def test_changed_tag_fails(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "tag.mp4"
    shutil.copy(sample_mp4, dst)
    mp4 = MP4(dst)
    assert mp4.tags is not None
    mp4.tags["©nam"] = ["Different"]
    mp4.save()
    report = verify(sample_mp4, dst)
    assert not report.ok and [c.name for c in report.failures] == ["tags"]


@requires_ffmpeg
def test_dropped_subtitle_fails(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "nosub.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(sample_mp4),
            "-map",
            "0:V",
            "-map",
            "0:a",
            "-c",
            "copy",
            "-map_chapters",
            "0",
            str(dst),
        ],
        check=True,
    )
    names = {c.name for c in verify(sample_mp4, dst).failures}
    assert "streams" in names


@requires_ffmpeg
def test_altered_audio_fails(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "audio.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(sample_mp4),
            "-map",
            "0:V",
            "-map",
            "0:a",
            "-map",
            "0:s",
            "-c:v",
            "copy",
            "-c:s",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            "-map_chapters",
            "0",
            str(dst),
        ],
        check=True,
    )
    assert "audio" in {c.name for c in verify(sample_mp4, dst).failures}


@requires_ffmpeg
def test_missing_frames_fail(sample_mp4: Path, tmp_path: Path) -> None:
    """Dropping a few frames stays within the duration tolerance but is caught."""
    dst = tmp_path / "short.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(sample_mp4),
            "-map",
            "0:V",
            "-map",
            "0:a",
            "-map",
            "0:s",
            "-c:v",
            "libx264",
            "-frames:v",
            "90",
            "-c:a",
            "copy",
            "-c:s",
            "copy",
            "-map_metadata",
            "0",
            "-map_chapters",
            "0",
            str(dst),
        ],
        check=True,
    )
    failed = [c.name for c in verify(sample_mp4, dst).failures]
    assert "frames" in failed
