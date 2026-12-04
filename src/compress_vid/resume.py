"""Persist work across cancelled runs so a restarted compression picks up where it stopped.

Two expensive things are saved in a hidden ``.<output name>.resume`` folder beside
the output:

* every VMAF score the CRF search measured (and the CRF it settled on), and
* the video encoded so far, as a series of independently encoded **chunks**.

Chunks start on source keyframes and are described by an exact frame count, so the
encoded chunks can be stream-copied back together without dropping or duplicating
a frame. A chunk is only considered done once it has been encoded completely,
checked and atomically renamed into place; a chunk interrupted half-way is simply
encoded again.

Saved progress is tied to a *fingerprint* of the source file, the settings and the
ffmpeg build. If any of them changes, the old progress is discarded rather than
mixed with incompatible work.
"""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from compress_vid.encode import (
    EncodeError,
    EncodeProgress,
    EncodeSettings,
    build_chunk_command,
    build_mux_command,
    run_ffmpeg,
)
from compress_vid.probe import MediaInfo, find_tool
from compress_vid.quality import ClipScore, QualityScore
from compress_vid.verify import video_frames

#: Suffix of the folder holding saved progress.
RESUME_SUFFIX = ".resume"
#: Bumped whenever the state layout changes, invalidating older saved progress.
STATE_VERSION = 1
#: Seek this far before a chunk's first frame, so rounding can never skip it.
SEEK_MARGIN = 0.001


def resume_dir(dst: Path) -> Path:
    """Folder holding saved progress for the output ``dst``."""
    return dst.with_name(f".{dst.name}{RESUME_SUFFIX}")


def is_resume_artifact(path: Path) -> bool:
    """Whether ``path`` lies inside a resume folder (and so is not a real source)."""
    return any(part.startswith(".") and part.endswith(RESUME_SUFFIX) for part in path.parts)


@functools.cache
def ffmpeg_version() -> str:
    """First line of ``ffmpeg -version``; chunks from different builds are never mixed."""
    proc = subprocess.run(
        [find_tool("ffmpeg"), "-hide_banner", "-version"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.splitlines()[0] if proc.stdout else "unknown"


# --------------------------------------------------------------------------- chunks


@dataclass(frozen=True, slots=True)
class Chunk:
    """One independently encoded slice of the primary video stream.

    Attributes:
        index: Position of the chunk, from 0.
        seek: Input seek position in seconds (relative to the file start, as ffmpeg's
            ``-ss`` expects); ``None`` for the first chunk, which reads from the start.
        frames: Exact number of frames in the chunk; ``None`` when the source's
            timestamps could not be read and the chunk simply covers the whole file.
        seconds: Approximate duration, used only for progress reporting.

    """

    index: int
    seek: float | None
    frames: int | None
    seconds: float

    @property
    def filename(self) -> str:
        """Name of the finished chunk file inside the resume folder."""
        return f"chunk{self.index:04d}.mp4"

    @property
    def temp_filename(self) -> str:
        """Name the chunk is encoded under until it is complete."""
        return f"chunk{self.index:04d}.tmp.mp4"


@dataclass(frozen=True, slots=True)
class Packet:
    """Presentation time and keyframe flag of one video packet."""

    pts: float
    key: bool


def read_video_packets(src: Path, stream_index: int) -> tuple[list[Packet], float] | None:
    """Read the timestamps and keyframe flags of one video stream, without decoding.

    Args:
        src: Source file.
        stream_index: Absolute index of the video stream.

    Returns:
        ``(packets sorted by presentation time, container start time)``, or ``None``
        if any packet lacks a timestamp (frame-exact chunking is then impossible).

    """
    proc = subprocess.run(
        [
            find_tool("ffprobe"),
            "-v",
            "error",
            "-select_streams",
            str(stream_index),
            "-show_entries",
            "packet=pts_time,flags:format=start_time",
            "-of",
            "json",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    data = json.loads(proc.stdout or "{}")
    packets: list[Packet] = []
    for raw in data.get("packets", []):
        pts = raw.get("pts_time")
        if pts in (None, "N/A"):
            return None
        packets.append(Packet(float(pts), "K" in raw.get("flags", "")))
    start = float(data.get("format", {}).get("start_time", 0) or 0)
    packets.sort(key=lambda p: p.pts)
    return packets, start


def plan_chunks(
    packets: list[Packet] | None,
    start_time: float,
    duration: float,
    chunk_seconds: float,
) -> list[Chunk]:
    """Split the video into chunks that start on keyframes.

    A new chunk begins at the first keyframe at least ``chunk_seconds`` after the
    previous chunk began. Frames are counted in presentation order, so open-GOP
    leading frames are attributed to the chunk that actually displays them.

    Args:
        packets: Output of :func:`read_video_packets` (``None`` = unknown timestamps).
        start_time: Container start time in seconds.
        duration: Media duration in seconds (for the last chunk's progress weight).
        chunk_seconds: Target chunk length.

    Returns:
        At least one chunk; together they cover every frame exactly once.

    """
    if not packets:
        return [Chunk(0, None, None, duration)]
    starts = [0]
    for i, packet in enumerate(packets):
        if packet.key and packet.pts - packets[starts[-1]].pts >= chunk_seconds:
            starts.append(i)
    # Half the smallest frame interval (capped) keeps the seek just before the keyframe.
    gaps = [b.pts - a.pts for a, b in zip(packets, packets[1:], strict=False) if b.pts > a.pts]
    margin = min(SEEK_MARGIN, min(gaps) / 2) if gaps else SEEK_MARGIN
    chunks = []
    for n, first in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(packets)
        seek = None if n == 0 else max(packets[first].pts - start_time - margin, 0.0)
        end_pts = packets[end].pts if end < len(packets) else start_time + duration
        chunks.append(Chunk(n, seek, end - first, max(end_pts - packets[first].pts, 0.0)))
    return chunks


# --------------------------------------------------------------------------- state


@dataclass(slots=True)
class ResumeState:
    """Saved progress for one output file, mirrored to ``state.json`` on every change.

    Attributes:
        directory: The resume folder.
        fingerprint: What the saved work depends on; a mismatch discards it.
        scores: VMAF results of every CRF evaluated so far.
        crf: CRF chosen by the search (or the fixed CRF), once known.
        vmaf: Mean VMAF of the chosen CRF, if a search ran.
        chunks: The chunk plan, once made.

    """

    directory: Path
    fingerprint: dict[str, Any]
    scores: dict[int, QualityScore]
    crf: int | None = None
    vmaf: float | None = None
    chunks: list[Chunk] | None = None

    @property
    def path(self) -> Path:
        """The ``state.json`` file."""
        return self.directory / "state.json"

    @classmethod
    def load(cls, directory: Path, fingerprint: dict[str, Any]) -> ResumeState:
        """Load saved progress, or start fresh if there is none or it is stale.

        Args:
            directory: The resume folder (created if missing).
            fingerprint: Description of the current source, settings and tools.

        Returns:
            The state; existing work is kept only when the fingerprint matches.

        """
        try:
            data = json.loads((directory / "state.json").read_text())
        except FileNotFoundError, json.JSONDecodeError, OSError:
            data = None
        if data is not None and data.get("fingerprint") == fingerprint:
            try:
                state = cls._from_json(directory, data)
            except KeyError, TypeError, ValueError:
                logger.warning("unreadable saved progress in {}; starting over", directory)
            else:
                logger.info("resuming from saved progress in {}", directory.name)
                return state
        elif data is not None or directory.exists():
            logger.info("saved progress in {} is stale; starting over", directory.name)
        discard(directory)
        state = cls(directory, fingerprint, {})
        state.save()
        return state

    @classmethod
    def _from_json(cls, directory: Path, data: dict[str, Any]) -> ResumeState:
        """Rebuild a state from its ``state.json`` contents."""
        scores = {
            int(crf): QualityScore(tuple(ClipScore(*clip) for clip in clips))
            for crf, clips in data["scores"].items()
        }
        chunks = [Chunk(**c) for c in data["chunks"]] if data["chunks"] is not None else None
        return cls(directory, data["fingerprint"], scores, data["crf"], data["vmaf"], chunks)

    def save(self) -> None:
        """Write ``state.json`` atomically so a kill mid-write cannot corrupt it."""
        self.directory.mkdir(parents=True, exist_ok=True)
        data = {
            "fingerprint": self.fingerprint,
            "scores": {
                str(crf): [[c.start, c.duration, c.vmaf] for c in score.clips]
                for crf, score in self.scores.items()
            },
            "crf": self.crf,
            "vmaf": self.vmaf,
            "chunks": [asdict(c) for c in self.chunks] if self.chunks is not None else None,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.replace(tmp, self.path)

    def record_score(self, crf: int, score: QualityScore) -> None:
        """Remember the VMAF result for ``crf``."""
        self.scores[crf] = score
        self.save()

    def chunk_done(self, chunk: Chunk) -> bool:
        """Whether ``chunk`` was already encoded completely."""
        return (self.directory / chunk.filename).is_file()


def fingerprint(src: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """Describe everything saved progress depends on.

    Args:
        src: Source file (its path, size and modification time are recorded).
        settings: Options that influence the search or the encode.

    Returns:
        A JSON-serialisable dict; saved progress is reused only if it is equal.

    """
    stat = src.stat()
    return {
        "version": STATE_VERSION,
        "source": str(src.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ffmpeg": ffmpeg_version(),
        **settings,
    }


def discard(directory: Path) -> None:
    """Delete a resume folder and everything in it (missing folders are fine)."""
    shutil.rmtree(directory, ignore_errors=True)


def prune_stale(root: Path, keep: Path | None = None) -> list[Path]:
    """Delete leftovers of unfinished compressions under ``root``, except one episode's.

    Only one video may be in flight at a time, so any ``*.partial.*`` file and any resume
    folder that does not belong to the output ``keep`` is debris from a run that was
    killed or from a different episode. Call it only while holding the compression lock
    and only on a folder this tool owns (it deletes without using the Trash).

    Args:
        root: Output tree to clean.
        keep: Output whose saved progress is preserved so it can resume (if any).

    Returns:
        The files and folders that were removed.

    """
    if not root.is_dir():
        return []
    keep_dir = resume_dir(keep).resolve() if keep is not None else None
    resume_dirs: list[Path] = []
    partials: list[Path] = []
    for path in root.rglob("*"):
        if is_resume_artifact(path.relative_to(root)):
            if path.is_dir() and path.name.endswith(RESUME_SUFFIX) and path.resolve() != keep_dir:
                if path.parent.name.endswith(RESUME_SUFFIX):
                    continue  # nested inside another resume folder; removed with it
                resume_dirs.append(path)
        elif path.is_file() and ".partial." in path.name:
            partials.append(path)
    removed: list[Path] = []
    for directory in resume_dirs:
        discard(directory)
        removed.append(directory)
    for partial in partials:
        partial.unlink(missing_ok=True)
        removed.append(partial)
    return removed


# --------------------------------------------------------------------------- encoding


class ChunkMismatchError(EncodeError):
    """A chunk came out with a different frame count than planned (unusual source)."""


def encode_chunks(
    src: Path,
    dst: Path,
    info: MediaInfo,
    settings: EncodeSettings,
    state: ResumeState,
    on_progress: EncodeProgress | None = None,
) -> int:
    """Encode every chunk not yet done, then join them all into ``dst``.

    Args:
        src: Source file.
        dst: Output file (the pipeline's ``.partial`` path).
        info: Probe result for ``src``.
        settings: Video encoder settings.
        state: Saved progress; ``state.chunks`` must be planned.
        on_progress: Optional ``(fraction, detail)`` callback covering the whole encode.

    Returns:
        How many chunks were reused from an earlier run.

    Raises:
        ChunkMismatchError: If a chunk has the wrong number of frames.
        EncodeError: If ffmpeg fails.

    """
    assert state.chunks is not None
    chunks = state.chunks
    total = sum(c.seconds for c in chunks) or 1.0
    done_seconds = sum(c.seconds for c in chunks if state.chunk_done(c))
    reused = sum(1 for c in chunks if state.chunk_done(c))
    if on_progress:
        resumed = f"resuming: {reused}/{len(chunks)} chunks already done" if reused else ""
        on_progress(done_seconds / total, resumed)

    for chunk in chunks:
        if state.chunk_done(chunk):
            continue
        tmp = state.directory / chunk.temp_filename
        label = f"chunk {chunk.index + 1}/{len(chunks)}"

        def report(
            fraction: float,
            detail: str,
            chunk: Chunk = chunk,
            label: str = label,
            before: float = done_seconds,
        ) -> None:
            """Map the chunk's own progress onto the whole encode."""
            if on_progress:
                overall = (before + fraction * chunk.seconds) / total
                on_progress(overall, f"{label} · {detail}" if detail else label)

        cmd = build_chunk_command(src, tmp, info, settings, seek=chunk.seek, frames=chunk.frames)
        try:
            run_ffmpeg(cmd, chunk.seconds, report)
            if chunk.frames is not None and (got := video_frames(tmp)) != chunk.frames:
                raise ChunkMismatchError(f"{label} has {got} frames, expected {chunk.frames}")
        except BaseException:
            tmp.unlink(missing_ok=True)  # never leave a half-written chunk behind
            raise
        os.replace(tmp, state.directory / chunk.filename)  # the chunk is now done
        done_seconds += chunk.seconds

    # Relative names: the concat demuxer resolves them against the list's folder.
    concat_list = state.directory / "chunks.ffconcat"
    concat_list.write_text(
        "ffconcat version 1.0\n" + "".join(f"file {c.filename}\n" for c in chunks)
    )
    if on_progress:
        on_progress(1.0, "joining chunks")
    try:
        run_ffmpeg(build_mux_command(concat_list, src, dst, info, settings.codec), 0.0)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return reused
