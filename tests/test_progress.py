"""Smoke test for the gradient progress display."""

import io

from rich.console import Console

from compress_vid.progress import CompressionProgress
from compress_vid.reporter import Stage


def test_task_and_subtask_rendering() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=140, color_system="truecolor")
    with CompressionProgress(console) as ui:
        ui.start_batch(2, 2000)
        ui.start_file("Episode 1.mp4", 1000)
        ui.start_stage(Stage.SEARCH, 4)
        ui.advance_stage(2, "CRF 22 → VMAF 95.6")
        ui.finish_stage()
        ui.start_stage(Stage.ENCODE, 1.0)
        ui.advance_stage(0.5, "40 fps · 1.6x")
        ui.finish_stage()
        ui.finish_file("compressed", "35% smaller (CRF 22, VMAF 95.6)", 1000)
        ui.start_file("Episode 2.mp4", 1000)
        ui.finish_file("skipped", "video is already hevc", 1000)
    text = buf.getvalue()
    assert "Library" in text and "Find CRF" in text and "Encode" in text
    assert "compressed" in text and "Episode 1.mp4" in text and "skipped" in text


def test_single_file_has_no_library_task() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=True, width=120)
    with CompressionProgress(console) as ui:
        ui.start_batch(1, 10)
        ui.start_file("a.mp4", 10)
        ui.finish_file("failed", "boom", 10)
    assert "Library" not in buf.getvalue()
