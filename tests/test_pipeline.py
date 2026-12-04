"""End-to-end tests for compress_vid.pipeline."""

import hashlib
import os
from pathlib import Path

from compress_vid.pipeline import Options, Status, compress_file
from compress_vid.probe import probe
from compress_vid.reporter import Stage
from compress_vid.verify import verify

from .conftest import RecordingReporter, requires_ffmpeg

# Fixed CRF keeps the tests fast; the VMAF search has its own test below.
FAST = Options(crf=30, preset="ultrafast", min_savings=0.0)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@requires_ffmpeg
def test_compress_preserves_everything_and_leaves_original(
    sample_mp4: Path, tmp_path: Path
) -> None:
    before = _sha(sample_mp4)
    mtime = sample_mp4.stat().st_mtime_ns
    dst = tmp_path / "out" / sample_mp4.name
    reporter = RecordingReporter()

    result = compress_file(sample_mp4, dst, FAST, reporter)

    assert result.status is Status.COMPRESSED, result.reason
    assert dst.name == sample_mp4.name
    assert probe(dst).primary_video is not None
    assert probe(dst).primary_video.codec_name == "hevc"  # type: ignore[union-attr]
    assert verify(sample_mp4, dst).ok
    assert _sha(sample_mp4) == before and sample_mp4.stat().st_mtime_ns == mtime
    assert dst.stat().st_mtime_ns == mtime  # modified date carried over
    assert not list(dst.parent.glob("*.partial.*"))
    assert reporter.stages() == [Stage.PROBE, Stage.ENCODE, Stage.TAGS, Stage.VERIFY]
    assert reporter.events[-1] == ("finished", "compressed")


@requires_ffmpeg
def test_vmaf_search_path(sample_mp4: Path, tmp_path: Path) -> None:
    opts = Options(preset="ultrafast", target_vmaf=60.0, min_savings=0.0, sample_clips=1)
    reporter = RecordingReporter()
    result = compress_file(sample_mp4, tmp_path / "o.mp4", opts, reporter)
    assert result.status is Status.COMPRESSED, result.reason
    assert result.vmaf is not None and result.vmaf >= 60.0
    assert Stage.SEARCH in reporter.stages()


@requires_ffmpeg
def test_existing_output_is_skipped(sample_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "o.mp4"
    dst.write_bytes(b"already here")
    assert compress_file(sample_mp4, dst, FAST).status is Status.EXISTS
    assert dst.read_bytes() == b"already here"


@requires_ffmpeg
def test_keeps_original_when_savings_too_small(sample_mp4: Path, tmp_path: Path) -> None:
    opts = Options(crf=30, preset="ultrafast", min_savings=0.999)
    dst = tmp_path / "o.mp4"
    result = compress_file(sample_mp4, dst, opts)
    assert result.status is Status.KEPT_ORIGINAL and not dst.exists()
    assert not list(tmp_path.glob("*.partial.*"))


@requires_ffmpeg
def test_dry_run_writes_nothing(sample_mp4: Path, tmp_path: Path) -> None:
    result = compress_file(sample_mp4, tmp_path / "o.mp4", Options(dry_run=True))
    assert result.status is Status.DRY_RUN and not any(tmp_path.iterdir())


@requires_ffmpeg
def test_replace_moves_original_to_trash(
    sample_mp4: Path, tmp_path: Path, monkeypatch: object
) -> None:
    home = tmp_path / "home"
    (home / ".Trash").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))  # type: ignore[attr-defined]
    work = tmp_path / "work" / sample_mp4.name
    work.parent.mkdir()
    work.write_bytes(sample_mp4.read_bytes())
    original = _sha(work)

    result = compress_file(
        work, work, Options(crf=30, preset="ultrafast", min_savings=0.0, replace=True)
    )

    assert result.status is Status.COMPRESSED, result.reason
    assert probe(work).primary_video.codec_name == "hevc"  # type: ignore[union-attr]
    trashed = list((home / ".Trash").iterdir())
    assert len(trashed) == 1 and _sha(trashed[0]) == original
    assert os.path.exists(work)


def test_failure_is_captured_not_raised(tmp_path: Path) -> None:
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    result = compress_file(bad, tmp_path / "out.mp4", FAST)
    assert result.status is Status.FAILED
