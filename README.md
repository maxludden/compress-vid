# compress-vid

Shrink video files as much as possible with **no perceptible loss of quality**, while leaving
everything else exactly as it was: title, artwork, description, cast and rating tags, chapters,
subtitles, audio tracks and the file name.

## What "no quality loss" means here

Re-encoding an already-lossy file (H.264 → HEVC) can never be mathematically lossless *and*
smaller, so `compress-vid` makes the loss **imperceptible and measures it**:

| Part | Treatment |
|---|---|
| Audio tracks | stream copy — bit-exact, verified by MD5 |
| Subtitles | stream copy — bit-exact, verified by MD5 |
| Chapters, tags, cover art, iTunes atoms | copied exactly, verified |
| File name, modified date | unchanged |
| Video | re-encoded to 10-bit HEVC (or AV1) at the **highest CRF that still clears a VMAF gate** |

For each file, a few short windows of the source are encoded and scored against the original
with [VMAF](https://github.com/Netflix/vmaf). The CRF is bisected to the highest value whose
mean VMAF is ≥ `--target-vmaf` (default 95) and whose worst window is within 2 points of it.
The finished file must then pass every check in `compress-vid verify` and be at least
`--min-savings` (default 10 %) smaller; otherwise the original is kept and nothing is written.

Files that are already HEVC/AV1/VP9, already low-bitrate, Dolby Vision, or contain tracks that
cannot be copied into the container are skipped with a reason.

## Install

Requires Python 3.14+, [uv](https://docs.astral.sh/uv/), and FFmpeg with `libx265` and
`libvmaf` (on macOS: `brew install ffmpeg-full`).

```bash
uv sync
uv run compress-vid --help
```

## Usage

```bash
# one file -> ./compressed/<same name>
uv run compress-vid compress "Episode 1.mp4"

# a whole tree, mirrored into a new folder
uv run compress-vid compress "~/Movies/Show" -o "~/Movies/Show (small)"

# see what would happen without encoding
uv run compress-vid compress "~/Movies/Show" --dry-run

# replace originals in place (originals are moved to the Trash, never deleted)
uv run compress-vid compress "~/Movies/Show" --replace

# inspect / check
uv run compress-vid probe "Episode 1.mp4"
uv run compress-vid verify "Episode 1.mp4" "compressed/Episode 1.mp4"
```

Useful options: `-t/--target-vmaf`, `--crf` (skip the search), `-p/--preset` (default `slow`
for HEVC, `4` for AV1), `-c/--codec hevc|av1`, `--min-savings`, `--sample-clips`,
`-n/--dry-run`, `--no-progress`. `--replace` asks for confirmation unless `-y/--yes` is given.
Global flags: `compress-vid --version`, `compress-vid -v <command>` for debug logging.

Exit codes: `0` success, `1` a file failed or nothing to do, `2` bad usage or missing
FFmpeg/ffprobe, `130` interrupted.

### Safety rules

* **Fully downloaded first.** If macOS has evicted a source file to iCloud (a "dataless" file),
  it is read end to end — shown as a *Download* stage — before it is probed or encoded, and is
  only used once macOS reports it as local. A file that cannot be downloaded fails (and is
  retried later) instead of stalling ffmpeg. `--dry-run` never triggers a download.
* **One video at a time.** Every run takes an exclusive lock (`~/Library/Caches/compress-vid/
  compress.lock`), so a second `compress-vid` or `compress-vid-auto` run is refused (exit 1)
  rather than encoding alongside the first. A cancel therefore leaves at most one unfinished
  video.
* **No leftover copies.** The idle-triggered batch deletes stray `*.partial.*` files and the
  saved progress of any episode other than the one being resumed, and cleans everything once
  the batch finishes. It only touches its own output folder.

Progress is shown with gradient bars from
[`rich-gradient`](https://github.com/maxludden/rich-gradient): an overall "Library" task, the
current file, and a subtask per stage (probe, CRF search, encode, tags, verify).

## As a library

```python
from pathlib import Path
from compress_vid import Options, compress_file

result = compress_file(Path("in.mp4"), Path("out/in.mp4"), Options(target_vmaf=96))
print(result.status, result.summary())
```

## Development

```bash
uv run ruff check . && uv run mypy src && uv run pytest
```
