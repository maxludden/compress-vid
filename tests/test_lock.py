"""Tests for compress_vid.lock (only one video compressed at a time)."""

import threading
from pathlib import Path

import pytest

from compress_vid.lock import AlreadyCompressingError, compression_lock, default_lock_path


def _try_from_other_thread(path: Path) -> list[BaseException]:
    """Attempt to take the lock from a different thread; return what it raised."""
    errors: list[BaseException] = []

    def attempt() -> None:
        try:
            with compression_lock(path):
                pass
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)

    thread = threading.Thread(target=attempt)
    thread.start()
    thread.join()
    return errors


def test_second_compression_is_refused_and_lock_is_released(tmp_path: Path) -> None:
    """While one compression holds the lock another is refused; afterwards it is free."""
    lock = tmp_path / "x.lock"
    with compression_lock(lock):
        errors = _try_from_other_thread(lock)
        assert len(errors) == 1 and isinstance(errors[0], AlreadyCompressingError)
        assert "already being compressed" in str(errors[0])
    assert _try_from_other_thread(lock) == []


def test_lock_is_reentrant_in_one_thread(tmp_path: Path) -> None:
    """A batch holds the lock and each file inside it asks again, which must not deadlock."""
    lock = tmp_path / "x.lock"
    with compression_lock(lock), compression_lock(lock):
        assert len(_try_from_other_thread(lock)) == 1
    with compression_lock(lock):  # fully released after the outer block
        pass


def test_lock_released_when_the_block_raises(tmp_path: Path) -> None:
    """A crash (or cancel) inside the block never leaves the lock held."""
    lock = tmp_path / "x.lock"
    with pytest.raises(SystemExit), compression_lock(lock):
        raise SystemExit(143)
    assert _try_from_other_thread(lock) == []


def test_default_path_honours_environment(tmp_path: Path) -> None:
    """The conftest override is what the default resolves to in tests."""
    assert default_lock_path() == tmp_path / "compress.lock"
