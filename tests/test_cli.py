"""Tests for compress_vid.cli."""

import shutil
from pathlib import Path

from typer.testing import CliRunner

from compress_vid.cli import app, collect_jobs

from .conftest import requires_ffmpeg

runner = CliRunner()


def test_collect_jobs_mirrors_directory_tree(tmp_path: Path) -> None:
    show = tmp_path / "Show"
    (show / "Season 1").mkdir(parents=True)
    (show / "Season 1" / "e1.mp4").write_bytes(b"x")
    (show / "Season 1" / "e1.partial.mp4").write_bytes(b"x")
    (show / "notes.txt").write_text("x")
    jobs = collect_jobs([show], None, replace=False)
    assert jobs == [
        (
            show.resolve() / "Season 1" / "e1.mp4",
            tmp_path.resolve() / "Show (compressed)" / "Season 1" / "e1.mp4",
        )
    ]


def test_collect_jobs_single_file_and_replace(tmp_path: Path) -> None:
    f = tmp_path / "a.mkv"
    f.write_bytes(b"x")
    assert collect_jobs([f], tmp_path / "o", False) == [
        (f.resolve(), (tmp_path / "o").resolve() / "a.mkv")
    ]
    assert collect_jobs([f], None, True) == [(f.resolve(), f.resolve())]


def test_help_runs() -> None:
    result = runner.invoke(app, ["compress", "--help"])
    assert result.exit_code == 0 and "--target-vmaf" in result.output


def test_replace_and_output_conflict(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    result = runner.invoke(app, ["compress", str(f), "--replace", "-o", str(tmp_path / "o")])
    assert result.exit_code != 0


def test_no_videos_found(tmp_path: Path) -> None:
    assert runner.invoke(app, ["compress", str(tmp_path)]).exit_code == 1


@requires_ffmpeg
def test_probe_command(sample_mp4: Path) -> None:
    result = runner.invoke(app, ["probe", str(sample_mp4)])
    assert result.exit_code == 0 and "h264" in result.output and "Chapters: 2" in result.output


@requires_ffmpeg
def test_verify_command(sample_mp4: Path, tmp_path: Path) -> None:
    copy = tmp_path / "c.mp4"
    shutil.copy(sample_mp4, copy)
    assert runner.invoke(app, ["verify", str(sample_mp4), str(copy)]).exit_code == 0


@requires_ffmpeg
def test_compress_command_end_to_end(sample_mp4: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = runner.invoke(
        app,
        [
            "compress",
            str(sample_mp4),
            "-o",
            str(out),
            "--crf",
            "30",
            "--preset",
            "ultrafast",
            "--min-savings",
            "0",
            "--no-progress",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out / sample_mp4.name).exists() and "compressed" in result.output


@requires_ffmpeg
def test_dry_run_command(sample_mp4: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    result = runner.invoke(
        app, ["compress", str(sample_mp4), "-o", str(out), "--dry-run", "--no-progress"]
    )
    assert result.exit_code == 0 and not out.exists()
