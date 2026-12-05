"""One-time offer to reinstall the idle-compression LaunchAgent after it was removed.

``automation/install.sh uninstall`` leaves a marker file in the automation's state folder.
The next time ``compress-vid`` is run by hand in a terminal, :func:`maybe_offer_reinstall`
asks once whether to put the automation back, then deletes the marker whatever the answer,
so the question never repeats. Non-interactive runs (scripts, pipes, tests) leave the
marker alone, so the question waits for a person to see it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

#: Folder the automation keeps its state in (mirrors ``auto.APP_DIR``).
APP_DIR = Path.home() / "Library" / "Application Support" / "compress-vid-auto"
#: Environment variable that moves the marker file (used by the tests).
MARKER_ENV = "COMPRESS_VID_REINSTALL_MARKER"
#: Installer script, found relative to this source checkout.
INSTALL_SCRIPT = Path(__file__).resolve().parents[2] / "automation" / "install.sh"


def default_marker_path() -> Path:
    """Return the marker path, honouring :data:`MARKER_ENV` when it is set."""
    override = os.environ.get(MARKER_ENV)
    return Path(override) if override else APP_DIR / "reinstall_prompt_pending"


def _run_installer(script: Path) -> int:
    """Run the installer script and return its exit code."""
    return subprocess.run(["/bin/bash", str(script)], check=False).returncode


def maybe_offer_reinstall(
    *,
    marker: Path | None = None,
    interactive: bool | None = None,
    confirm: Callable[[str], bool],
    echo: Callable[[str], None],
    script: Path = INSTALL_SCRIPT,
    run_installer: Callable[[Path], int] = _run_installer,
) -> bool | None:
    """Ask once whether to reinstall the automation, if a pending marker exists.

    Args:
        marker: Marker file to check; defaults to :func:`default_marker_path`.
        interactive: Whether a person is at the terminal; defaults to stdin being a TTY.
        confirm: Asks a yes/no question and returns the answer.
        echo: Prints a line for the user.
        script: The installer to run on a yes.
        run_installer: Runs ``script`` and returns its exit code.

    Returns:
        ``None`` if nothing was asked, otherwise whether the user chose to reinstall.

    """
    marker = marker or default_marker_path()
    if interactive is None:
        interactive = sys.stdin.isatty()
    if not marker.exists() or not interactive:
        return None

    # Remove the marker before asking, so Ctrl-C at the prompt still counts as "asked".
    marker.unlink(missing_ok=True)
    if not confirm("The idle compression automation is uninstalled. Reinstall it now?"):
        echo(f"Left uninstalled. Reinstall any time with: {script}")
        return False
    if not script.exists():
        echo(f"Installer not found at {script}; run automation/install.sh from the project.")
        return True
    code = run_installer(script)
    if code != 0:
        echo(f"Installer failed (exit {code}); run {script} to retry.")
    return True
