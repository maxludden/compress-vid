"""Make sure a source video is fully on disk before it is compressed.

macOS can evict iCloud-backed files to save space. An evicted ("dataless") file keeps its
name and size, but its contents live only in iCloud until something reads them. Compressing
one directly would stall ffmpeg on on-demand downloads, so the pipeline first pulls the
whole file down with :func:`ensure_local`.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from loguru import logger

#: ``st_flags`` bit macOS sets on a file whose contents are not stored on this Mac.
SF_DATALESS = 0x40000000
#: Bytes read per step while downloading (also the progress granularity).
CHUNK_BYTES = 8 * 1024 * 1024
#: How long to wait for macOS to clear the dataless flag after the last byte was read.
SETTLE_SECONDS = 60.0

#: ``(fraction, detail)`` callback, shaped like the pipeline's stage progress.
DownloadProgress = Callable[[float, str], None]


class DownloadError(OSError):
    """A file could not be brought fully onto the disk."""


def file_flags(path: Path) -> int:
    """The BSD ``st_flags`` of ``path`` (0 on platforms without them)."""
    return getattr(os.stat(path), "st_flags", 0)


def is_dataless(path: Path) -> bool:
    """Whether ``path`` is an evicted cloud file whose contents are not on disk."""
    return bool(file_flags(path) & SF_DATALESS)


def ensure_local(
    path: Path,
    on_progress: DownloadProgress | None = None,
    settle_seconds: float = SETTLE_SECONDS,
) -> bool:
    """Download ``path`` completely if macOS has evicted it to iCloud.

    Reading a dataless file makes macOS materialise it, so the file is simply read from
    start to finish (which also gives real progress). It counts as local only once the
    dataless flag is gone, so a half-downloaded file is never handed to ffmpeg.

    Args:
        path: The video that is about to be compressed.
        on_progress: Optional ``(fraction, detail)`` callback.
        settle_seconds: How long to wait for the flag to clear after reading.

    Returns:
        ``True`` if a download was needed, ``False`` if the file was already on disk.

    Raises:
        DownloadError: If reading fails, or the file is still not local afterwards.

    """
    if not is_dataless(path):
        return False
    size = path.stat().st_size
    logger.info("{} is not downloaded from iCloud yet; downloading {} MB", path.name, size // 10**6)
    buffer = bytearray(CHUNK_BYTES)
    done = 0
    try:
        with path.open("rb", buffering=0) as handle:
            while count := handle.readinto(buffer):
                done += count
                if on_progress:
                    on_progress(min(done / size, 1.0) if size else 1.0, f"{done // 10**6} MB")
    except OSError as exc:
        raise DownloadError(f"could not download {path.name} from iCloud: {exc}") from exc

    deadline = time.monotonic() + settle_seconds
    while is_dataless(path):
        if time.monotonic() >= deadline:
            raise DownloadError(f"{path.name} is still not fully downloaded from iCloud")
        time.sleep(1.0)
    logger.info("{} downloaded", path.name)
    return True
