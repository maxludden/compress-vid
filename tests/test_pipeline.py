"""End-to-end tests for compress_vid.pipeline."""

import hashlib
import os
import threading
from pathlib import Path

import pytest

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


def test_dataless_source_is_downloaded_before_it_is_probed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An evicted file is pulled down (as its own stage) before anything reads it."""
    from compress_vid import pipeline

    src = tmp_path / "e.mp4"
    src.write_bytes(b"x" * 10)
    order: list[str] = []
    monkeypatch.setattr(pipeline, "is_dataless", lambda p: not order)  # local once "downloaded"

    def fake_download(path: Path, on_progress: object = None) -> bool:
        order.append("download")
        return True

    def fake_probe(path: Path) -> object:
        order.append("probe")
        raise RuntimeError("stop here")

    monkeypatch.setattr(pipeline, "ensure_local", fake_download)
    monkeypatch.setattr(pipeline, "probe", fake_probe)
    reporter = RecordingReporter()

    result = compress_file(src, tmp_path / "o" / "e.mp4", Options(), reporter)

    assert order == ["download", "probe"]
    assert reporter.stages()[:2] == [Stage.DOWNLOAD, Stage.PROBE]
    assert result.status is Status.FAILED


def test_failed_download_fails_the_file_without_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If iCloud can't deliver the file it is reported as failed, not half-compressed."""
    from compress_vid import pipeline
    from compress_vid.local import DownloadError

    src = tmp_path / "e.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(pipeline, "is_dataless", lambda p: True)

    def boom(path: Path, on_progress: object = None) -> bool:
        raise DownloadError("could not download e.mp4 from iCloud: offline")

    monkeypatch.setattr(pipeline, "ensure_local", boom)
    monkeypatch.setattr(pipeline, "probe", lambda p: pytest.fail("must not probe"))
    result = compress_file(src, tmp_path / "o.mp4", Options())
    assert result.status is Status.FAILED
    assert "offline" in result.reason
    assert not (tmp_path / "o.mp4").exists()


def test_dry_run_never_downloads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dry run on an evicted file reports it would download, without reading it."""
    from compress_vid import pipeline

    src = tmp_path / "e.mp4"
    src.write_bytes(b"x")
    monkeypatch.setattr(pipeline, "is_dataless", lambda p: True)
    monkeypatch.setattr(pipeline, "ensure_local", lambda *a, **k: pytest.fail("no download"))
    result = compress_file(src, tmp_path / "o.mp4", Options(dry_run=True))
    assert result.status is Status.DRY_RUN
    assert "download" in result.reason


def test_second_compression_is_refused_while_one_runs(tmp_path: Path) -> None:
    """compress_file raises instead of encoding next to another running compression."""
    from compress_vid.lock import AlreadyCompressingError, compression_lock

    src = tmp_path / "e.mp4"
    src.write_bytes(b"x")
    errors: list[BaseException] = []

    def attempt() -> None:
        try:
            compress_file(src, tmp_path / "o.mp4", Options())
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    with compression_lock():
        thread = threading.Thread(target=attempt)
        thread.start()
        thread.join()
    assert len(errors) == 1 and isinstance(errors[0], AlreadyCompressingError)


def test_prune_root_removes_other_episodes_debris_before_compressing(tmp_path: Path) -> None:
    """With prune_root set, stale partials and other episodes' progress are deleted first."""
    from compress_vid.resume import resume_dir

    dest = tmp_path / "dest"
    dest.mkdir()
    stale = dest / "01 Old.mp4"
    resume_dir(stale).mkdir()
    (resume_dir(stale) / "chunk0000.mp4").write_bytes(b"x" * 100)
    (dest / "09 Killed.partial.mp4").write_bytes(b"x" * 100)
    src = tmp_path / "e.mp4"
    src.write_bytes(b"x")
    target = dest / "e.mp4"
    target.write_bytes(b"already compressed")  # EXISTS: returns right after the prune

    result = compress_file(src, target, Options(prune_root=dest))

    assert result.status is Status.EXISTS
    assert not resume_dir(stale).exists()
    assert not (dest / "09 Killed.partial.mp4").exists()
    assert target.read_bytes() == b"already compressed"
