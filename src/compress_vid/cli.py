"""Command-line interface: ``compress-vid compress | probe | verify``."""

from __future__ import annotations

from contextlib import nullcontext
from enum import StrEnum
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.text import Text

from compress_vid.lock import AlreadyCompressingError, compression_lock
from compress_vid.pipeline import Options, Result, Status, compress_file
from compress_vid.plan import SUPPORTED_SUFFIXES
from compress_vid.probe import ProbeError, ToolNotFoundError, probe
from compress_vid.progress import CompressionProgress
from compress_vid.reinstall import maybe_offer_reinstall
from compress_vid.reporter import NullReporter, ProgressReporter
from compress_vid.resume import is_resume_artifact
from compress_vid.verify import verify as verify_pair


class Codec(StrEnum):
    """Video codecs the encoder supports."""

    HEVC = "hevc"
    AV1 = "av1"


#: x265 preset names, fastest to slowest.
X265_PRESETS = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
)
#: Codec-appropriate preset used when ``--preset`` is omitted.
DEFAULT_PRESETS: dict[Codec, str] = {Codec.HEVC: "slow", Codec.AV1: "4"}
#: Legal CRF bounds for each encoder (x265: 0-51, SVT-AV1: 0-63).
CRF_LIMITS: dict[Codec, tuple[int, int]] = {Codec.HEVC: (0, 51), Codec.AV1: (0, 63)}

# Exit codes, kept in one place so scripts can rely on them.
EXIT_FAILED = 1
EXIT_TOOL_ERROR = 2
EXIT_INTERRUPTED = 130

# Help-panel names that group the many ``compress`` options in ``--help``.
_OUTPUT = "Output"
_QUALITY = "Quality"
_ENCODER = "Encoder"
_DISPLAY = "Display"

app = typer.Typer(
    help=(
        "Shrink videos with no perceptible quality loss. Video is re-encoded to HEVC/AV1 at "
        "the highest CRF that still meets a VMAF quality gate; audio, subtitles, chapters, "
        "artwork, tags and file names are preserved bit-for-bit."
    ),
    no_args_is_help=True,
    rich_markup_mode="rich",
)
console = Console()
err_console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    """Print the installed version and exit (eager ``--version`` handler)."""
    if value:
        try:
            console.print(f"compress-vid {version('compress-vid')}")
        except PackageNotFoundError:  # running from an uninstalled checkout
            console.print("compress-vid (unknown version)")
        raise typer.Exit()


def configure_logging(level: str) -> None:
    """Route loguru output through the shared console so it never tears live progress bars.

    Args:
        level: Minimum loguru level to show, e.g. ``"INFO"``.

    """
    logger.remove()
    logger.add(
        lambda m: err_console.print(Text.from_ansi(str(m)), end=""),
        colorize=True,
        format="<dim>{time:HH:mm:ss}</dim> <level>{level: <7}</level> {message}",
        level=level,
    )


def resolve_preset(codec: Codec, preset: str | None) -> str:
    """Return a validated encoder preset, defaulting per codec.

    Args:
        codec: The chosen codec.
        preset: The user's ``--preset`` value, or ``None`` for the codec default.

    Returns:
        The preset string to hand to the encoder.

    Raises:
        typer.BadParameter: If the preset is not valid for ``codec``.

    """
    if preset is None:
        return DEFAULT_PRESETS[codec]
    if codec is Codec.HEVC and preset not in X265_PRESETS:
        raise typer.BadParameter(
            f"x265 presets are: {', '.join(X265_PRESETS)}", param_hint="--preset"
        )
    if codec is Codec.AV1 and not (preset.isdigit() and 0 <= int(preset) <= 13):
        raise typer.BadParameter("SVT-AV1 presets are 0 (slowest) to 13", param_hint="--preset")
    return preset


@app.callback()
def main_callback(
    ctx: typer.Context,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logging.")] = False,
    _version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
        ),
    ] = False,
) -> None:
    """Shrink videos with no perceptible quality loss."""
    ctx.obj = {"verbose": verbose}
    configure_logging("DEBUG" if verbose else "INFO")
    if not ctx.resilient_parsing:
        maybe_offer_reinstall(confirm=lambda q: typer.confirm(q, default=False), echo=console.print)


def _mb(n: int) -> str:
    """Format a byte count as MiB."""
    return f"{n / 1_048_576:,.1f} MB"


def collect_jobs(paths: list[Path], output: Path | None, replace: bool) -> list[tuple[Path, Path]]:
    """Expand input paths into ``(source, destination)`` pairs.

    Directories are searched recursively and mirrored under the output directory.
    Without ``-o``: a directory ``D`` goes to ``D (compressed)`` beside it and a
    file goes to a ``compressed`` folder beside it. With ``--replace`` the
    destination is the source itself.

    Args:
        paths: Files and/or directories given on the command line.
        output: Output directory, if given.
        replace: Whether files are replaced in place.

    Returns:
        Sorted, de-duplicated job pairs; ``*.partial.*`` leftovers and the chunks
        inside resume folders are ignored.

    """
    jobs: dict[Path, Path] = {}
    for root in paths:
        root = root.expanduser().resolve()
        if root.is_dir():
            files = sorted(
                f
                for f in root.rglob("*")
                if f.is_file()
                and f.suffix.lower() in SUPPORTED_SUFFIXES
                and ".partial." not in f.name
                and not is_resume_artifact(f.relative_to(root))
                and not f.name.startswith("._")
            )
            if output is not None:
                base = output.expanduser().resolve()
                if len(paths) > 1:
                    base /= root.name
            else:
                base = root.parent / f"{root.name} (compressed)"
            for f in files:
                jobs[f] = f if replace else base / f.relative_to(root)
        elif root.is_file():
            if replace:
                jobs[root] = root
            else:
                base = output.expanduser().resolve() if output else root.parent / "compressed"
                jobs[root] = base / root.name
        else:
            raise typer.BadParameter(f"{root} does not exist")
    return sorted(jobs.items())


def _summary_table(results: list[Result]) -> Table:
    """Build the end-of-run summary table."""
    table = Table(title="Summary", title_justify="left")
    for col in ("File", "Status", "Before", "After", "Saved", "CRF", "VMAF"):
        table.add_column(col, justify="left" if col in ("File", "Status") else "right")
    for r in results:
        done = r.status is Status.COMPRESSED
        table.add_row(
            r.source.name,
            Text(
                r.status.value,
                style="green"
                if done
                else "yellow"
                if r.status is Status.KEPT_ORIGINAL
                else "red"
                if r.status is Status.FAILED
                else "dim",
            ),
            _mb(r.bytes_before),
            _mb(r.bytes_after) if done else "-",
            f"{r.saved_fraction:.0%}" if done else (r.reason[:40] or "-"),
            str(r.crf) if r.crf is not None else "-",
            f"{r.vmaf:.1f}" if r.vmaf is not None else "-",
        )
    done_results = [r for r in results if r.status is Status.COMPRESSED]
    if done_results:
        before = sum(r.bytes_before for r in done_results)
        after = sum(r.bytes_after for r in done_results)
        table.add_section()
        table.add_row(
            "Total",
            f"{len(done_results)} compressed",
            _mb(before),
            _mb(after),
            f"{1 - after / before:.0%}",
            "",
            "",
        )
    return table


@app.command()
def compress(
    ctx: typer.Context,
    paths: Annotated[
        list[Path],
        typer.Argument(help="Video files and/or directories.", exists=True, show_default=False),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output directory (directory trees are mirrored).",
            file_okay=False,
            rich_help_panel=_OUTPUT,
        ),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace",
            help="Replace originals in place after verification (originals go to the Trash).",
            rich_help_panel=_OUTPUT,
        ),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes", "-y", help="Don't ask before replacing originals.", rich_help_panel=_OUTPUT
        ),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            "-n",
            help="Show what would be compressed without encoding.",
            rich_help_panel=_OUTPUT,
        ),
    ] = False,
    target_vmaf: Annotated[
        float,
        typer.Option(
            "--target-vmaf",
            "-t",
            min=0.0,
            max=100.0,
            help="Required mean VMAF of the sampled windows (higher = safer).",
            rich_help_panel=_QUALITY,
        ),
    ] = 95.0,
    crf: Annotated[
        int | None,
        typer.Option(
            min=0,
            help="Use a fixed CRF instead of searching with VMAF.",
            rich_help_panel=_QUALITY,
        ),
    ] = None,
    min_savings: Annotated[
        float,
        typer.Option(
            min=0.0,
            max=1.0,
            help="Keep the original unless at least this fraction (0-1) is saved.",
            rich_help_panel=_QUALITY,
        ),
    ] = 0.10,
    sample_clips: Annotated[
        int,
        typer.Option(min=1, help="Windows scored in the CRF search.", rich_help_panel=_QUALITY),
    ] = 3,
    sample_seconds: Annotated[
        float,
        typer.Option(
            min=1.0, help="Length of each scored window in seconds.", rich_help_panel=_QUALITY
        ),
    ] = 8.0,
    codec: Annotated[
        Codec,
        typer.Option(
            "--codec", "-c", case_sensitive=False, help="Video codec.", rich_help_panel=_ENCODER
        ),
    ] = Codec.HEVC,
    preset: Annotated[
        str | None,
        typer.Option(
            "--preset",
            "-p",
            help="Encoder preset: x265 name (default slow) or 0-13 for AV1 (default 4).",
            show_default=False,
            rich_help_panel=_ENCODER,
        ),
    ] = None,
    chunk_seconds: Annotated[
        float,
        typer.Option(
            min=10.0,
            help="Encode in chunks of about this many seconds; a cancelled run resumes "
            "from the last finished chunk.",
            rich_help_panel=_ENCODER,
        ),
    ] = 120.0,
    fresh: Annotated[
        bool,
        typer.Option(
            "--fresh",
            help="Ignore saved progress from an interrupted run and start over.",
            rich_help_panel=_ENCODER,
        ),
    ] = False,
    progress: Annotated[
        bool,
        typer.Option(
            "--progress/--no-progress", help="Show progress bars.", rich_help_panel=_DISPLAY
        ),
    ] = True,
) -> None:
    """Compress videos, keeping audio, subtitles, chapters, artwork and tags intact.

    [dim]Examples:[/dim]

      compress-vid compress "Episode 1.mp4"

      compress-vid compress ~/Movies/Show -o ~/Movies/Show-small

      compress-vid compress ~/Movies/Show --replace --dry-run
    """
    if replace and output is not None:
        raise typer.BadParameter("--replace and --output are mutually exclusive")
    lo, hi = CRF_LIMITS[codec]
    if crf is not None and not lo <= crf <= hi:
        raise typer.BadParameter(f"{codec} CRF must be {lo}-{hi}", param_hint="--crf")

    options = Options(
        codec=codec.value,
        preset=resolve_preset(codec, preset),
        crf=crf,
        target_vmaf=target_vmaf,
        min_savings=min_savings,
        sample_clips=sample_clips,
        sample_seconds=sample_seconds,
        replace=replace,
        dry_run=dry_run,
        chunk_seconds=chunk_seconds,
        fresh=fresh,
    )
    jobs = collect_jobs(paths, output, replace)
    if not jobs:
        err_console.print("[yellow]No supported video files found.[/]")
        raise typer.Exit(EXIT_FAILED)

    if replace and not dry_run and not yes:
        typer.confirm(
            f"Replace {len(jobs)} original file(s) in place? Originals go to the Trash.",
            abort=True,
        )

    # While bars are live, only warnings are logged (unless -v) so they don't flood the display.
    if progress and not (ctx.obj or {}).get("verbose"):
        configure_logging("WARNING")

    results: list[Result] = []
    try:
        # One video at a time, even across separate runs (a dry run encodes nothing).
        with nullcontext() if dry_run else compression_lock():
            if progress:
                with CompressionProgress(console) as ui:
                    results = _run(jobs, options, ui)
            else:
                results = _run(jobs, options, NullReporter())
    except AlreadyCompressingError as exc:
        err_console.print(f"[red]{exc}; wait for it to finish (or cancel it) and try again.[/]")
        raise typer.Exit(EXIT_FAILED) from exc
    except ToolNotFoundError as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(EXIT_TOOL_ERROR) from exc
    except KeyboardInterrupt:
        err_console.print(
            "\n[yellow]Interrupted; progress was saved. Run the same command again to resume.[/]"
        )
        raise typer.Exit(EXIT_INTERRUPTED) from None

    console.print(_summary_table(results))
    if any(r.status is Status.FAILED for r in results):
        raise typer.Exit(EXIT_FAILED)


def _run(
    jobs: list[tuple[Path, Path]], options: Options, reporter: ProgressReporter
) -> list[Result]:
    """Compress every job, reporting progress."""
    reporter.start_batch(len(jobs), sum(src.stat().st_size for src, _ in jobs))
    return [compress_file(src, dst, options, reporter) for src, dst in jobs]


@app.command("probe")
def probe_command(
    file: Annotated[
        Path, typer.Argument(help="Video file to inspect.", exists=True, dir_okay=False)
    ],
) -> None:
    """Show the streams and chapters of a video file."""
    try:
        info = probe(file)
    except (ProbeError, ToolNotFoundError) as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(EXIT_TOOL_ERROR) from exc
    table = Table(
        title=f"{file.name}  ({info.duration:.1f}s, {_mb(info.size)})", title_justify="left"
    )
    for col in ("#", "Type", "Codec", "Details", "Lang"):
        table.add_column(col)
    for s in info.streams:
        detail = ""
        if s.codec_type == "video":
            detail = f"{s.width}x{s.height} {s.pix_fmt}" + (" cover art" if s.attached_pic else "")
        elif s.codec_type == "audio":
            detail = f"{s.channels}ch" + (f" {s.bit_rate // 1000} kbps" if s.bit_rate else "")
        table.add_row(str(s.index), s.codec_type, s.codec_name, detail, s.language or "")
    console.print(table)
    console.print(f"Chapters: {len(info.chapters)}")


@app.command("verify")
def verify_command(
    original: Annotated[Path, typer.Argument(help="The source file.", exists=True, dir_okay=False)],
    compressed: Annotated[
        Path, typer.Argument(help="The compressed file.", exists=True, dir_okay=False)
    ],
) -> None:
    """Check that a compressed file preserved audio, subtitles, chapters, tags and artwork."""
    try:
        report = verify_pair(original, compressed)
    except (ProbeError, ToolNotFoundError) as exc:
        err_console.print(f"[red]{exc}[/]")
        raise typer.Exit(EXIT_TOOL_ERROR) from exc
    for check in report.checks:
        mark = "[green]✔[/]" if check.ok else "[red]✘[/]"
        console.print(
            f"{mark} {check.name}" + (f"  [dim]{check.detail}[/]" if check.detail else "")
        )
    raise typer.Exit(0 if report.ok else EXIT_FAILED)


def main() -> None:
    """Entry point for ``python -m compress_vid``."""
    app(prog_name="compress-vid")


if __name__ == "__main__":
    main()
