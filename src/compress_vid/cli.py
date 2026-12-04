"""Command-line interface: ``compress-vid compress | probe | verify``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.text import Text

from compress_vid.encode import CRF_RANGES
from compress_vid.pipeline import Options, Result, Status, compress_file
from compress_vid.plan import SUPPORTED_SUFFIXES
from compress_vid.probe import ProbeError, ToolNotFoundError, probe
from compress_vid.progress import CompressionProgress
from compress_vid.reporter import NullReporter, ProgressReporter
from compress_vid.verify import verify as verify_pair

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
        Sorted, de-duplicated job pairs; ``*.partial.*`` leftovers are ignored.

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
    paths: Annotated[list[Path], typer.Argument(help="Video files and/or directories.")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output directory (directory trees are mirrored)."),
    ] = None,
    replace: Annotated[
        bool,
        typer.Option(
            "--replace",
            help="Replace originals in place after verification (originals go to the Trash).",
        ),
    ] = False,
    target_vmaf: Annotated[
        float, typer.Option(help="Required mean VMAF of the sampled windows (higher = safer).")
    ] = 95.0,
    crf: Annotated[
        int | None, typer.Option(help="Use a fixed CRF instead of searching with VMAF.")
    ] = None,
    preset: Annotated[
        str, typer.Option(help="Encoder preset (x265 name, or 0-13 for AV1).")
    ] = "slow",
    codec: Annotated[str, typer.Option(help="Video codec: hevc or av1.")] = "hevc",
    min_savings: Annotated[
        float, typer.Option(help="Keep the original unless at least this fraction is saved.")
    ] = 0.10,
    sample_clips: Annotated[int, typer.Option(help="Windows scored in the CRF search.")] = 3,
    sample_seconds: Annotated[float, typer.Option(help="Length of each scored window.")] = 8.0,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show what would be compressed without encoding.")
    ] = False,
    progress: Annotated[
        bool, typer.Option("--progress/--no-progress", help="Show progress bars.")
    ] = True,
) -> None:
    """Compress videos, keeping audio, subtitles, chapters, artwork and tags intact."""
    if codec not in CRF_RANGES:
        raise typer.BadParameter(
            f"codec must be one of: {', '.join(CRF_RANGES)}", param_hint="--codec"
        )
    if replace and output is not None:
        raise typer.BadParameter("--replace and --output are mutually exclusive")

    options = Options(
        codec=codec,
        preset=preset,
        crf=crf,
        target_vmaf=target_vmaf,
        min_savings=min_savings,
        sample_clips=sample_clips,
        sample_seconds=sample_seconds,
        replace=replace,
        dry_run=dry_run,
    )
    try:
        jobs = collect_jobs(paths, output, replace)
    except typer.BadParameter:
        raise
    if not jobs:
        console.print("[yellow]No supported video files found.[/]")
        raise typer.Exit(1)

    # Route logs through the same console so they do not tear the live bars.
    logger.remove()
    logger.add(
        lambda m: console.print(Text.from_ansi(str(m)), end=""),
        colorize=True,
        format="<dim>{time:HH:mm:ss}</dim> <level>{level: <7}</level> {message}",
        level="WARNING" if progress else "INFO",
    )

    results: list[Result] = []
    try:
        if progress:
            with CompressionProgress(console) as ui:
                results = _run(jobs, options, ui)
        else:
            results = _run(jobs, options, NullReporter())
    except ToolNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from exc
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted; partial files were removed.[/]")
        raise typer.Exit(130) from None

    console.print(_summary_table(results))
    if any(r.status is Status.FAILED for r in results):
        raise typer.Exit(1)


def _run(
    jobs: list[tuple[Path, Path]], options: Options, reporter: ProgressReporter
) -> list[Result]:
    """Compress every job, reporting progress."""
    reporter.start_batch(len(jobs), sum(src.stat().st_size for src, _ in jobs))
    return [compress_file(src, dst, options, reporter) for src, dst in jobs]


@app.command("probe")
def probe_command(file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    """Show the streams, chapters and tags of a video file."""
    try:
        info = probe(file)
    except (ProbeError, ToolNotFoundError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(2) from exc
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
    original: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    compressed: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
) -> None:
    """Check that a compressed file preserved audio, subtitles, chapters, tags and artwork."""
    report = verify_pair(original, compressed)
    for check in report.checks:
        mark = "[green]✔[/]" if check.ok else "[red]✘[/]"
        console.print(
            f"{mark} {check.name}" + (f"  [dim]{check.detail}[/]" if check.detail else "")
        )
    raise typer.Exit(0 if report.ok else 1)


def main() -> None:
    """Entry point for ``python -m compress_vid``."""
    app(prog_name="compress-vid")


if __name__ == "__main__":
    main()
