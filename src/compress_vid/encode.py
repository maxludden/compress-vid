"""Build and run the ffmpeg command that re-encodes the video stream.

Only the video is re-encoded. Audio, subtitles, chapters, attachments and stream
metadata are stream-copied so they stay bit-exact.
"""

from __future__ import annotations

import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from compress_vid.plan import MP4_SUFFIXES
from compress_vid.probe import MediaInfo, StreamInfo, find_tool

#: Called with ``(fraction_done, detail)`` while ffmpeg runs.
EncodeProgress = Callable[[float, str], None]

#: Default CRF and search window per codec: ``(default, lowest, highest)``.
CRF_RANGES: dict[str, tuple[int, int, int]] = {
    "hevc": (18, 14, 32),
    "av1": (26, 20, 40),
}


class EncodeError(RuntimeError):
    """Raised when ffmpeg exits with an error."""


@dataclass(frozen=True, slots=True)
class EncodeSettings:
    """Video encoder settings.

    Attributes:
        codec: ``"hevc"`` (libx265) or ``"av1"`` (SVT-AV1).
        crf: Constant rate factor; lower is higher quality and larger.
        preset: Encoder preset (x265 names such as ``"slow"``; SVT-AV1 uses 0-13).

    """

    codec: str = "hevc"
    crf: int = 18
    preset: str = "slow"

    def with_crf(self, crf: int) -> EncodeSettings:
        """Return a copy with a different CRF."""
        return EncodeSettings(self.codec, crf, self.preset)


def output_pix_fmt(video: StreamInfo) -> str:
    """Pick a 10-bit pixel format matching the source's chroma subsampling.

    10-bit output compresses flat-shaded content better and avoids banding even
    for 8-bit sources.
    """
    return f"yuv{video.chroma}p10le"


def _video_args(video: StreamInfo, settings: EncodeSettings, mp4: bool) -> list[str]:
    """Encoder-specific arguments for the video stream."""
    pix_fmt = output_pix_fmt(video)
    if settings.codec == "hevc":
        params = ["aq-mode=3", "log-level=error"]
        if video.is_hdr:
            params += ["hdr10-opt=1", "repeat-headers=1"]
        args = [
            "-c:v",
            "libx265",
            "-preset",
            settings.preset,
            "-crf",
            str(settings.crf),
            "-pix_fmt",
            pix_fmt,
            "-x265-params",
            ":".join(params),
        ]
        if mp4:
            args += ["-tag:v", "hvc1"]  # required for QuickTime/Apple playback
    elif settings.codec == "av1":
        preset = settings.preset if settings.preset.isdigit() else "4"
        args = [
            "-c:v",
            "libsvtav1",
            "-preset",
            preset,
            "-crf",
            str(settings.crf),
            "-pix_fmt",
            pix_fmt,
        ]
    else:
        raise ValueError(f"unsupported codec {settings.codec!r}")
    # Carry colour description through untouched so players render identically.
    for flag, value in (
        ("-color_primaries", video.color_primaries),
        ("-color_trc", video.color_transfer),
        ("-colorspace", video.color_space),
        ("-color_range", video.color_range),
    ):
        if value and value != "unknown":
            args += [flag, value]
    return args


def build_command(
    src: Path,
    dst: Path,
    info: MediaInfo,
    settings: EncodeSettings,
    *,
    clip: tuple[float, float] | None = None,
) -> list[str]:
    """Build the ffmpeg command line.

    Args:
        src: Source file.
        dst: Destination file (extension selects the container).
        info: Probe result for ``src``.
        settings: Video encoder settings.
        clip: Optional ``(start, duration)`` in seconds. A clip encodes only the
            first video stream, with no audio or subtitles; used for quality probes.

    Returns:
        The argument list, ready for :func:`subprocess.Popen`.

    Raises:
        ValueError: If ``info`` has no video stream.

    """
    video = info.primary_video
    if video is None:
        raise ValueError("no video stream to encode")
    mp4 = dst.suffix.lower() in MP4_SUFFIXES
    cmd = _ffmpeg_prefix()
    if clip is not None:
        cmd += ["-ss", f"{clip[0]:.3f}", "-t", f"{clip[1]:.3f}"]
    cmd += ["-i", str(src)]
    if clip is not None:
        cmd += ["-map", "0:V:0", "-an", "-sn", "-dn"]
    else:
        # Capital V skips cover-art "video" streams; the artwork is restored by tags.py.
        cmd += ["-map", "0:V", "-map", "0:a?", "-map", "0:s?"]
        if not mp4:
            cmd += ["-map", "0:t?"]  # Matroska attachments (fonts, cover art)
    cmd += _video_args(video, settings, mp4)
    cmd += ["-fps_mode", "passthrough"]
    if clip is None:
        cmd += ["-c:a", "copy", "-c:s", "copy", "-map_metadata", "0", "-map_chapters", "0"]
        if not mp4:
            cmd += ["-c:t", "copy"]
        else:
            cmd += ["-movflags", "+faststart"]
    cmd.append(str(dst))
    return cmd


def _ffmpeg_prefix() -> list[str]:
    """Common leading ffmpeg arguments: quiet, overwrite, machine-readable progress."""
    return [
        find_tool("ffmpeg"),
        "-hide_banner",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-progress",
        "pipe:1",
        "-nostats",
    ]


def build_chunk_command(
    src: Path,
    dst: Path,
    info: MediaInfo,
    settings: EncodeSettings,
    *,
    seek: float | None,
    frames: int | None,
) -> list[str]:
    """Build the command encoding one chunk of the primary video stream (video only).

    Args:
        src: Source file.
        dst: Chunk file (``.mp4``: its timestamps survive concatenation exactly).
        info: Probe result for ``src``.
        settings: Video encoder settings.
        seek: Input seek in seconds, landing just before the chunk's first keyframe.
        frames: Exact number of frames to encode (``None`` = to the end).

    Returns:
        The argument list.

    Raises:
        ValueError: If ``info`` has no video stream.

    """
    video = info.primary_video
    if video is None:
        raise ValueError("no video stream to encode")
    cmd = _ffmpeg_prefix()
    if seek is not None:
        # Input seeking decodes from the previous keyframe and drops every frame
        # before the seek point, so the chunk starts exactly on its first frame.
        cmd += ["-ss", f"{seek:.6f}"]
    cmd += ["-i", str(src), "-map", f"0:{video.index}", "-an", "-sn", "-dn"]
    if frames is not None:
        cmd += ["-frames:v", str(frames)]
    # mp4=False: the hvc1 tag and faststart only matter in the final file.
    cmd += _video_args(video, settings, mp4=False)
    cmd += ["-fps_mode", "passthrough", str(dst)]
    return cmd


def build_mux_command(
    concat_list: Path, src: Path, dst: Path, info: MediaInfo, codec: str
) -> list[str]:
    """Build the command joining encoded chunks and copying every other stream from ``src``.

    Nothing is re-encoded: the chunks are concatenated with the concat demuxer, and
    audio, subtitles, attachments, chapters and metadata are stream-copied from the
    source exactly as a single-pass encode would have done.

    Args:
        concat_list: ffconcat file listing the chunks in order.
        src: Original source file.
        dst: Output file (extension selects the container).
        info: Probe result for ``src``.
        codec: Codec the chunks were encoded with (``"hevc"`` needs the ``hvc1`` tag).

    Returns:
        The argument list.

    """
    mp4 = dst.suffix.lower() in MP4_SUFFIXES
    cmd = _ffmpeg_prefix()
    cmd += ["-f", "concat", "-safe", "0", "-i", str(concat_list), "-i", str(src)]
    cmd += ["-map", "0:v", "-map", "1:a?", "-map", "1:s?"]
    if not mp4:
        cmd += ["-map", "1:t?"]  # Matroska attachments (fonts, cover art)
    cmd += ["-c", "copy", "-map_metadata", "1", "-map_chapters", "1"]
    video = info.primary_video
    if video is not None and video.language:
        # The video comes from the chunks, so restore its language tag explicitly.
        cmd += ["-metadata:s:v:0", f"language={video.language}"]
    if mp4:
        cmd += ["-movflags", "+faststart"]
        if codec == "hevc":
            cmd += ["-tag:v", "hvc1"]  # required for QuickTime/Apple playback
    cmd.append(str(dst))
    return cmd


def run_ffmpeg(
    cmd: list[str],
    duration: float,
    on_progress: EncodeProgress | None = None,
) -> None:
    """Run an ffmpeg command started with ``-progress pipe:1``, reporting progress.

    Args:
        cmd: Command from :func:`build_command`.
        duration: Expected output duration in seconds, used to compute the fraction.
        on_progress: Optional callback receiving ``(fraction, detail)`` updates.

    Raises:
        EncodeError: If ffmpeg exits non-zero.

    """
    with tempfile.TemporaryFile("w+") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True)
        fps = speed = ""
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                key, _, value = line.strip().partition("=")
                if key == "fps":
                    fps = value
                elif key == "speed":
                    speed = value
                elif key == "out_time_us" and on_progress and duration > 0:
                    try:
                        done = int(value) / 1_000_000 / duration
                    except ValueError:
                        continue
                    detail = f"{fps} fps · {speed}" if fps and speed else ""
                    on_progress(min(max(done, 0.0), 1.0), detail)
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if code != 0:
            err.seek(0)
            tail = err.read().strip().splitlines()[-5:]
            raise EncodeError("ffmpeg failed: " + " | ".join(tail))


def encode_file(
    src: Path,
    dst: Path,
    info: MediaInfo,
    settings: EncodeSettings,
    on_progress: EncodeProgress | None = None,
) -> None:
    """Re-encode the video of ``src`` into ``dst``, copying everything else.

    Args:
        src: Source file.
        dst: Destination file; removed again if encoding fails.
        info: Probe result for ``src``.
        settings: Video encoder settings.
        on_progress: Optional ``(fraction, detail)`` callback.

    Raises:
        EncodeError: If ffmpeg fails.

    """
    try:
        run_ffmpeg(build_command(src, dst, info, settings), info.duration, on_progress)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
