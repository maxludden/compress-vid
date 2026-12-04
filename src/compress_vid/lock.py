"""Guarantee that only one video is being compressed at any moment.

Two encodes at once would double the disk and CPU load, and a cancel would leave two
half-finished videos behind. :func:`compression_lock` is an exclusive, non-blocking
``flock`` shared by every entry point (the CLI, the idle-triggered batch and library
callers), so a second compression is refused instead of running alongside the first.
"""

from __future__ import annotations

import fcntl
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

#: Environment variable that moves the lock file (used by the tests).
LOCK_ENV = "COMPRESS_VID_LOCK"

# Re-entrancy is tracked per thread: the batch holds the lock for its whole run and each
# file inside it asks again, while a *different* thread is still refused.
_held = threading.local()


class AlreadyCompressingError(RuntimeError):
    """Another video is already being compressed."""


def default_lock_path() -> Path:
    """Where the lock file lives (``$COMPRESS_VID_LOCK`` or a per-user cache folder)."""
    override = os.environ.get(LOCK_ENV)
    if override:
        return Path(override)
    return Path.home() / "Library" / "Caches" / "compress-vid" / "compress.lock"


@contextmanager
def compression_lock(path: Path | None = None) -> Iterator[None]:
    """Hold the single-compression lock for the duration of the block.

    Re-entrant within one thread, so a batch can hold it across all its files.

    Args:
        path: Lock file; defaults to :func:`default_lock_path`.

    Raises:
        AlreadyCompressingError: If another process or thread holds the lock.

    """
    depth = getattr(_held, "depth", 0)
    if depth:
        _held.depth = depth + 1
        try:
            yield
        finally:
            _held.depth -= 1
        return

    lock = path or default_lock_path()
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            holder = lock.read_text().strip()
            who = f" (pid {holder})" if holder else ""
            raise AlreadyCompressingError(
                f"another video is already being compressed{who}"
            ) from exc
        handle.truncate(0)
        handle.write(str(os.getpid()))
        handle.flush()
        _held.depth = 1
        try:
            yield
        finally:
            _held.depth = 0
            fcntl.flock(handle, fcntl.LOCK_UN)
