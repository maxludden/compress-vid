"""Rich progress display with a task and subtasks, drawn with gradient bars.

Layout while compressing a library::

    Library            ━━━━━━━━━━━━━━╸━━━━━━  3/8   0:12:41  0:20:12
      Episode 4.mp4    ━━━━━━━━━━━━━━━━━━━━━  42%   0:03:01
        ↳ Find CRF     ━━━━━━━━━━━━━━━━━━━━━  4/4   CRF 22 → VMAF 95.6
        ↳ Encode       ━━━━━━━━━╸━━━━━━━━━━━  61%   38 fps · 1.6x

The overall task is shown only for batches of more than one file. Stage subtasks
are removed when their file finishes, leaving a one-line result in the scrollback.
"""

from __future__ import annotations

from types import TracebackType

from rich.console import Console
from rich.progress import (
    Progress,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text
from rich_gradient.progress_bar import GradientBarColumn

from compress_vid.reporter import Stage

RUNNING_COLORS = ["#38bdf8", "#818cf8", "#a855f7"]
FINISHED_COLORS = ["#22c55e", "#a3e635"]
_STATUS_STYLE = {
    "compressed": "green",
    "skipped": "dim",
    "exists": "dim",
    "kept original": "yellow",
    "dry run": "cyan",
    "failed": "bold red",
}


class CompressionProgress:
    """Gradient task/subtask progress display implementing ``ProgressReporter``.

    Use as a context manager. All bars share one :class:`~rich.progress.Progress`
    so they refresh together, and ``console`` should also be the sink for log
    output so lines do not tear the live display.

    Args:
        console: Console to draw on (a new one is created if omitted).

    """

    def __init__(self, console: Console | None = None) -> None:
        """Create the display; nothing is drawn until the context is entered."""
        self.console = console or Console()
        self._progress = Progress(
            TextColumn("{task.description}", table_column=None),
            GradientBarColumn(bar_width=32, colors=RUNNING_COLORS, finished_colors=FINISHED_COLORS),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            TextColumn("[dim]{task.fields[detail]}"),
            console=self.console,
            transient=False,
        )
        self._batch: TaskID | None = None
        self._file: TaskID | None = None
        self._stage: TaskID | None = None
        self._file_name = ""
        self._stages: list[TaskID] = []
        self._batch_bytes = 0

    def __enter__(self) -> CompressionProgress:
        """Start the live display."""
        self._progress.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Stop the live display."""
        self._progress.stop()

    def start_batch(self, files: int, total_bytes: int) -> None:
        """Add the overall task when more than one file will be processed."""
        self._batch_bytes = total_bytes
        if files > 1:
            self._batch = self._progress.add_task("[bold]Library", total=files, detail="")

    def start_file(self, name: str, size: int) -> None:
        """Add a pulsing task for the file (it becomes determinate once encoding starts)."""
        self._file_name = name
        indent = "  " if self._batch is not None else ""
        self._file = self._progress.add_task(f"{indent}[bold]{name}", total=None, detail="")

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        """Add a subtask for ``stage``; the file task mirrors the stage's progress."""
        indent = "    " if self._batch is not None else "  "
        self._stage = self._progress.add_task(
            f"{indent}[cyan]↳ {stage.value}", total=total, detail=detail
        )
        self._stages.append(self._stage)
        if self._file is not None and stage is Stage.ENCODE:
            self._progress.update(self._file, total=100, completed=0)

    def advance_stage(self, completed: float, detail: str = "") -> None:
        """Update the current stage (and the file task during encoding)."""
        if self._stage is None:
            return
        self._progress.update(self._stage, completed=completed, detail=detail)
        task = self._progress.tasks[self._stage]
        if self._file is not None and task.total:
            self._progress.update(self._file, completed=100 * completed / task.total, detail=detail)

    def finish_stage(self, detail: str = "") -> None:
        """Mark the current stage complete."""
        if self._stage is None:
            return
        task = self._progress.tasks[self._stage]
        self._progress.update(
            self._stage, completed=task.total, detail=detail or task.fields["detail"]
        )
        self._stage = None

    def finish_file(self, status: str, detail: str, size: int) -> None:
        """Remove this file's tasks, print its result, and advance the overall task."""
        for task_id in self._stages:
            self._progress.remove_task(task_id)
        self._stages.clear()
        self._stage = None
        if self._file is not None:
            self._progress.remove_task(self._file)
            self._file = None
        style = _STATUS_STYLE.get(status, "")
        line = Text.assemble((f"{status:<14}", style), f"{self._file_name}  ", (detail, "dim"))
        self._progress.console.print(line)
        if self._batch is not None:
            self._progress.update(self._batch, advance=1)
