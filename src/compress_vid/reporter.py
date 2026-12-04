"""Progress-reporting interface used by the pipeline (no Rich dependency)."""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol


class Stage(StrEnum):
    """The stages of compressing one file; each is shown as a progress subtask."""

    DOWNLOAD = "Download"  # only shown when the file had been evicted to iCloud
    PROBE = "Probe"
    SEARCH = "Find CRF"
    ENCODE = "Encode"
    TAGS = "Tags"
    VERIFY = "Verify"


class ProgressReporter(Protocol):
    """Receives progress events from the pipeline."""

    def start_batch(self, files: int, total_bytes: int) -> None:
        """A batch of ``files`` files totalling ``total_bytes`` is about to run."""

    def start_file(self, name: str, size: int) -> None:
        """Work on one file begins."""

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        """A stage of the current file begins; it has ``total`` steps."""

    def advance_stage(self, completed: float, detail: str = "") -> None:
        """The current stage has completed ``completed`` of its steps."""

    def finish_stage(self, detail: str = "") -> None:
        """The current stage is done."""

    def finish_file(self, status: str, detail: str, size: int) -> None:
        """Work on the current file ended with ``status``."""


class NullReporter:
    """A reporter that ignores every event."""

    def start_batch(self, files: int, total_bytes: int) -> None:
        """Ignore the event."""

    def start_file(self, name: str, size: int) -> None:
        """Ignore the event."""

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        """Ignore the event."""

    def advance_stage(self, completed: float, detail: str = "") -> None:
        """Ignore the event."""

    def finish_stage(self, detail: str = "") -> None:
        """Ignore the event."""

    def finish_file(self, status: str, detail: str, size: int) -> None:
        """Ignore the event."""
