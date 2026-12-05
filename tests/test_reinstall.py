"""Tests for compress_vid.reinstall."""

from pathlib import Path

from compress_vid.reinstall import default_marker_path, maybe_offer_reinstall


class Recorder:
    """Collects prompts, messages and installer runs."""

    def __init__(self, answer: bool, code: int = 0) -> None:
        self.answer = answer
        self.code = code
        self.questions: list[str] = []
        self.lines: list[str] = []
        self.ran: list[Path] = []

    def confirm(self, q: str) -> bool:
        self.questions.append(q)
        return self.answer

    def echo(self, line: str) -> None:
        self.lines.append(line)

    def run(self, script: Path) -> int:
        self.ran.append(script)
        return self.code


def _offer(marker: Path, rec: Recorder, script: Path, interactive: bool = True) -> bool | None:
    return maybe_offer_reinstall(
        marker=marker,
        interactive=interactive,
        confirm=rec.confirm,
        echo=rec.echo,
        script=script,
        run_installer=rec.run,
    )


def _setup(tmp_path: Path) -> tuple[Path, Path]:
    marker = tmp_path / "pending"
    marker.touch()
    script = tmp_path / "install.sh"
    script.write_text("#!/bin/bash\n")
    return marker, script


def test_no_marker_asks_nothing(tmp_path: Path) -> None:
    rec = Recorder(answer=True)
    assert _offer(tmp_path / "missing", rec, tmp_path / "install.sh") is None
    assert rec.questions == [] and rec.ran == []


def test_non_interactive_keeps_marker(tmp_path: Path) -> None:
    marker, script = _setup(tmp_path)
    rec = Recorder(answer=True)
    assert _offer(marker, rec, script, interactive=False) is None
    assert marker.exists() and rec.questions == []


def test_yes_runs_installer_once(tmp_path: Path) -> None:
    marker, script = _setup(tmp_path)
    rec = Recorder(answer=True)
    assert _offer(marker, rec, script) is True
    assert rec.ran == [script] and not marker.exists()
    # Second run: marker gone, so no repeat question.
    assert _offer(marker, rec, script) is None
    assert len(rec.questions) == 1


def test_no_skips_installer_and_clears_marker(tmp_path: Path) -> None:
    marker, script = _setup(tmp_path)
    rec = Recorder(answer=False)
    assert _offer(marker, rec, script) is False
    assert rec.ran == [] and not marker.exists()
    assert str(script) in rec.lines[0]


def test_installer_failure_is_reported(tmp_path: Path) -> None:
    marker, script = _setup(tmp_path)
    rec = Recorder(answer=True, code=3)
    assert _offer(marker, rec, script) is True
    assert "exit 3" in rec.lines[0]


def test_missing_installer_is_reported(tmp_path: Path) -> None:
    marker = tmp_path / "pending"
    marker.touch()
    rec = Recorder(answer=True)
    assert _offer(marker, rec, tmp_path / "nope.sh") is True
    assert rec.ran == [] and "not found" in rec.lines[0]


def test_marker_env_override(tmp_path: Path) -> None:
    # conftest points MARKER_ENV into tmp_path.
    assert default_marker_path() == tmp_path / "reinstall_prompt_pending"
