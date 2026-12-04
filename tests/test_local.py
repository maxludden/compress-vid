"""Tests for compress_vid.local (making sure iCloud files are on disk)."""

from pathlib import Path

import pytest

from compress_vid import local
from compress_vid.local import SF_DATALESS, DownloadError, ensure_local, is_dataless


def _flags_clearing_after(reads: list[int], calls_needed: int):  # type: ignore[no-untyped-def]
    """Fake ``file_flags``: dataless until it has been asked ``calls_needed`` times."""

    def fake(path: Path) -> int:
        reads.append(1)
        return SF_DATALESS if len(reads) <= calls_needed else 0

    return fake


def test_local_file_needs_no_download(tmp_path: Path) -> None:
    """An ordinary file is already on disk, so nothing is read."""
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 100)
    assert not is_dataless(f)
    assert ensure_local(f) is False


def test_dataless_file_is_read_completely_and_reports_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An evicted file is read start to finish and counts as local once the flag clears."""
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 1000)
    monkeypatch.setattr(local, "CHUNK_BYTES", 300)
    # 1st call: initial check; 2nd: first settle check (after the read) -> clears.
    monkeypatch.setattr(local, "file_flags", _flags_clearing_after([], 1))
    seen: list[float] = []
    assert ensure_local(f, lambda frac, detail: seen.append(frac), settle_seconds=5) is True
    assert seen[-1] == 1.0
    assert seen == sorted(seen) and len(seen) == 4  # 300+300+300+100 bytes


def test_never_downloaded_file_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """If macOS never clears the flag, the file is not handed on as local."""
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x" * 10)
    monkeypatch.setattr(local, "file_flags", lambda path: SF_DATALESS)
    with pytest.raises(DownloadError, match="still not fully downloaded"):
        ensure_local(f, settle_seconds=0)


def test_unreadable_file_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A read failure (e.g. no network) becomes a DownloadError naming the file."""
    folder = tmp_path / "a.mp4"
    folder.mkdir()  # opening a directory for reading fails with an OSError
    monkeypatch.setattr(local, "file_flags", lambda path: SF_DATALESS)
    with pytest.raises(DownloadError, match=r"could not download a\.mp4"):
        ensure_local(folder, settle_seconds=0)
