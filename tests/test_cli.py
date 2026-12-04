"""Tests for compress_vid.cli."""

import shutil
import threading
from pathlib import Path

from typer.testing import CliRunner, Result

from compress_vid.cli import app, collect_jobs

from .conftest import requires_ffmpeg

runner = CliRunner()


def test_collect_jobs_mirrors_directory_tree(tmp_path: Path) -> None:
    show = tmp_path / "Show"
    (show / "Season 1").mkdir(parents=True)
    (show / "Season 1" / "e1.mp4").write_bytes(b"x")
    (show / "Season 1" / "e1.partial.mp4").write_bytes(b"x")
    (show / "Season 1" / ".e1.mp4.resume").mkdir()
    (show / "Season 1" / ".e1.mp4.resume" / "chunk0000.mp4").write_bytes(b"x")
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


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and "compress-vid" in result.output


def test_codec_is_validated_by_enum(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    result = runner.invoke(app, ["compress", str(f), "--codec", "vp9"])
    assert result.exit_code == 2


def test_codec_is_case_insensitive(tmp_path: Path) -> None:
    # An empty directory gets past option parsing and fails only for "no videos".
    assert runner.invoke(app, ["compress", str(tmp_path), "-c", "AV1"]).exit_code == 1


def test_range_checks_reject_bad_values(tmp_path: Path) -> None:
    for args in (["--target-vmaf", "101"], ["--min-savings", "1.5"], ["--sample-clips", "0"]):
        assert runner.invoke(app, ["compress", str(tmp_path), *args]).exit_code == 2


def test_crf_limit_depends_on_codec(tmp_path: Path) -> None:
    assert runner.invoke(app, ["compress", str(tmp_path), "--crf", "60"]).exit_code == 2
    assert (
        runner.invoke(app, ["compress", str(tmp_path), "-c", "av1", "--crf", "60"]).exit_code == 1
    )


def test_missing_path_is_rejected() -> None:
    assert runner.invoke(app, ["compress", "/no/such/video.mp4"]).exit_code == 2


def test_resolve_preset_defaults_and_validation() -> None:
    import pytest
    import typer

    from compress_vid.cli import Codec, resolve_preset

    assert resolve_preset(Codec.HEVC, None) == "slow"
    assert resolve_preset(Codec.AV1, None) == "4"
    assert resolve_preset(Codec.AV1, "8") == "8"
    for codec, bad in ((Codec.HEVC, "8"), (Codec.AV1, "slow"), (Codec.AV1, "14")):
        with pytest.raises(typer.BadParameter):
            resolve_preset(codec, bad)


def test_replace_asks_for_confirmation(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    result = runner.invoke(app, ["compress", str(f), "--replace", "--no-progress"], input="n\n")
    assert result.exit_code == 1 and "Aborted" in result.output


def test_compress_refuses_while_another_compression_runs(tmp_path: Path) -> None:
    """A second `compress` run exits 1 with a clear message instead of encoding in parallel."""
    from compress_vid.lock import compression_lock

    src = tmp_path / "a.mp4"
    src.write_bytes(b"x")
    out = tmp_path / "o"
    outcomes: list[Result] = []

    def second_run() -> None:
        outcomes.append(runner.invoke(app, ["compress", str(src), "-o", str(out), "--no-progress"]))

    with compression_lock():  # stands in for the run that is already encoding
        thread = threading.Thread(target=second_run)
        thread.start()
        thread.join()
    assert outcomes[0].exit_code == 1
    assert "already being compressed" in outcomes[0].output
    assert not out.exists()
