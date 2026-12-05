"""Shared fixtures: a small synthetic MP4 with tags, cover art, chapters and subtitles."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from mutagen.mp4 import MP4, MP4Cover, MP4FreeForm

from compress_vid.lock import LOCK_ENV
from compress_vid.reinstall import MARKER_ENV
from compress_vid.reporter import Stage


@pytest.fixture(autouse=True)
def isolated_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the compression lock at a temp file so tests never touch the real one."""
    monkeypatch.setenv(LOCK_ENV, str(tmp_path / "compress.lock"))
    # Never let a test consume (or be prompted by) the real reinstall marker.
    monkeypatch.setenv(MARKER_ENV, str(tmp_path / "reinstall_prompt_pending"))


def _have_encoders() -> bool:
    """Whether ffmpeg with libx265 and libvmaf is available."""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        return False
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
    ).stdout
    filters = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, check=False
    ).stdout
    return "libx265" in out and "libx264" in out and "libvmaf" in filters


requires_ffmpeg = pytest.mark.skipif(not _have_encoders(), reason="needs ffmpeg with x265+vmaf")


@pytest.fixture(scope="session")
def sample_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 4 s H.264/AAC MP4 with mov_text subtitles, chapters, iTunes tags and cover art."""
    if not _have_encoders():
        pytest.skip("needs ffmpeg with x265+vmaf")
    d = tmp_path_factory.mktemp("media")
    srt = d / "subs.srt"
    srt.write_text("1\n00:00:00,500 --> 00:00:02,000\nHello world\n")
    meta = d / "chapters.txt"
    meta.write_text(
        ";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=2000\ntitle=One\n"
        "[CHAPTER]\nTIMEBASE=1/1000\nSTART=2000\nEND=4000\ntitle=Two\n"
    )
    out = d / "Sample Episode.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=24:duration=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=4",
            "-i",
            str(srt),
            "-i",
            str(meta),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:s",
            "-map_metadata",
            "3",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-c:s",
            "mov_text",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:s:0",
            "language=eng",
            str(out),
        ],
        check=True,
    )
    cover = d / "cover.png"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:size=64x64",
            "-frames:v",
            "1",
            str(cover),
        ],
        check=True,
    )
    mp4 = MP4(out)
    assert mp4.tags is not None
    mp4.tags["©nam"] = ["Sample Episode"]
    mp4.tags["tvsh"] = ["Sample Show"]
    mp4.tags["desc"] = ["A short description"]
    mp4.tags["tvsn"] = [1]
    mp4.tags["tves"] = [3]
    mp4.tags["covr"] = [MP4Cover(cover.read_bytes(), imageformat=MP4Cover.FORMAT_PNG)]
    mp4.tags["----:com.apple.iTunes:iTunEXTC"] = [MP4FreeForm(b"us-tv|TV-14|400|")]
    mp4.save()
    return out


class RecordingReporter:
    """A ProgressReporter that records every event for assertions."""

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def start_batch(self, files: int, total_bytes: int) -> None:
        self.events.append(("batch", files))

    def start_file(self, name: str, size: int) -> None:
        self.events.append(("file", name))

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        self.events.append(("stage", stage))

    def advance_stage(self, completed: float, detail: str = "") -> None:
        self.events.append(("advance", completed))

    def finish_stage(self, detail: str = "") -> None:
        self.events.append(("done_stage", None))

    def finish_file(self, status: str, detail: str, size: int) -> None:
        self.events.append(("finished", status))

    def stages(self) -> list[Stage]:
        return [e[1] for e in self.events if e[0] == "stage"]  # type: ignore[misc]
