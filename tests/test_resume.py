"""Tests for compress_vid.resume: chunk planning, saved state and interrupted runs."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

import compress_vid.encode as encode
import compress_vid.pipeline as pipeline
import compress_vid.resume as resume
from compress_vid.encode import EncodeSettings
from compress_vid.pipeline import Options, Status, compress_file
from compress_vid.probe import MediaInfo, StreamInfo
from compress_vid.quality import ClipScore, QualityScore
from compress_vid.reporter import Stage
from compress_vid.resume import (
    Chunk,
    Packet,
    ResumeState,
    is_resume_artifact,
    plan_chunks,
    resume_dir,
)
from compress_vid.verify import verify, video_frames

from .conftest import RecordingReporter, requires_ffmpeg

# ----------------------------------------------------------------- pure helpers


def _packets(frames: int, fps: float = 24.0, gop: int = 24) -> list[Packet]:
    return [Packet(i / fps, i % gop == 0) for i in range(frames)]


def test_chunks_start_on_keyframes_and_cover_every_frame() -> None:
    chunks = plan_chunks(_packets(240), 0.0, 10.0, chunk_seconds=3.0)
    assert [c.frames for c in chunks] == [72, 72, 72, 24]
    assert sum(c.frames or 0 for c in chunks) == 240
    assert chunks[0].seek is None
    # Seek lands just before the keyframe (3 s), never after it.
    assert chunks[1].seek is not None and 2.99 < chunks[1].seek < 3.0
    assert sum(c.seconds for c in chunks) == pytest.approx(10.0)


def test_chunks_never_start_between_keyframes() -> None:
    # 1.5 s target with keyframes every 1 s: each chunk must wait for the 2 s keyframe.
    chunks = plan_chunks(_packets(144), 0.0, 6.0, chunk_seconds=1.5)
    assert [c.frames for c in chunks] == [48, 48, 48]


def test_chunk_seek_is_relative_to_container_start() -> None:
    packets = [Packet(p.pts + 5.0, p.key) for p in _packets(96)]
    chunks = plan_chunks(packets, 5.0, 4.0, chunk_seconds=2.0)
    assert chunks[1].seek is not None and 1.99 < chunks[1].seek < 2.0


def test_open_gop_leading_frames_belong_to_the_chunk_that_shows_them() -> None:
    # Presentation-ordered packets: a keyframe at 1.0 s with no other keyframes after it.
    packets = sorted(_packets(48, gop=24), key=lambda p: p.pts)
    chunks = plan_chunks(packets, 0.0, 2.0, chunk_seconds=1.0)
    assert [c.frames for c in chunks] == [24, 24]


def test_unknown_timestamps_fall_back_to_one_whole_file_chunk() -> None:
    assert plan_chunks(None, 0.0, 12.5, 3.0) == [Chunk(0, None, None, 12.5)]


def test_short_video_is_a_single_chunk() -> None:
    chunks = plan_chunks(_packets(48), 0.0, 2.0, chunk_seconds=120.0)
    assert len(chunks) == 1 and chunks[0].frames == 48


def test_resume_artifacts_are_recognised(tmp_path: Path) -> None:
    dst = tmp_path / "Show" / "Episode 1.mp4"
    folder = resume_dir(dst)
    assert folder.name == ".Episode 1.mp4.resume"
    assert is_resume_artifact(folder / "chunk0000.mp4")
    assert not is_resume_artifact(dst)
    assert not is_resume_artifact(tmp_path / "my.resume" / "x.mp4")  # not hidden


def test_state_round_trips_and_stale_state_is_discarded(tmp_path: Path) -> None:
    folder = tmp_path / ".o.mp4.resume"
    fp = {"version": 1, "size": 10}
    state = ResumeState.load(folder, fp)
    state.record_score(22, QualityScore((ClipScore(0.0, 8.0, 96.5),)))
    state.crf, state.vmaf = 22, 96.5
    state.chunks = [Chunk(0, None, 24, 1.0), Chunk(1, 0.999, 24, 1.0)]
    state.save()
    (folder / "chunk0000.mp4").write_bytes(b"done")

    again = ResumeState.load(folder, fp)
    assert again.crf == 22 and again.vmaf == 96.5
    assert again.scores[22].mean == 96.5
    assert again.chunks == state.chunks
    assert again.chunk_done(state.chunks[0]) and not again.chunk_done(state.chunks[1])

    fresh = ResumeState.load(folder, {**fp, "size": 11})  # source changed
    assert fresh.crf is None and not fresh.scores and fresh.chunks is None
    assert not (folder / "chunk0000.mp4").exists()


def test_corrupt_state_starts_over(tmp_path: Path) -> None:
    folder = tmp_path / ".o.mp4.resume"
    folder.mkdir()
    (folder / "state.json").write_text("{not json")
    state = ResumeState.load(folder, {"v": 1})
    assert state.crf is None and (folder / "state.json").is_file()


# ----------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def keyframed_mp4(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A 6 s open-GOP H.264/AAC MP4 with a keyframe every second (so it chunks)."""
    out = tmp_path_factory.mktemp("resume") / "Keyframed.mp4"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=24000/1001:duration=6",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=6",
                "-c:v",
                "libx264",
                "-g",
                "24",
                "-bf",
                "3",
                "-x264-params",
                "open-gop=1",
                "-crf",
                "14",
                "-c:a",
                "aac",
                "-metadata:s:a:0",
                "language=eng",
                str(out),
            ],
            check=True,
        )
    except FileNotFoundError, subprocess.CalledProcessError:
        pytest.skip("needs ffmpeg with libx264")
    return out


CHUNKED = Options(crf=30, preset="ultrafast", min_savings=0.0, chunk_seconds=2.0)


class _Cancel(KeyboardInterrupt):
    """Stands in for the user pressing Ctrl-C."""


class _Terminate(SystemExit):
    """Stands in for the panel's Cancel (SIGTERM, which auto.py turns into SystemExit)."""


class InterruptingReporter(RecordingReporter):
    """Raises :class:`_Cancel` the first time a progress detail contains ``trigger``."""

    def __init__(self, trigger: str, exc: type[BaseException] = _Cancel) -> None:
        super().__init__()
        self.trigger = trigger
        self.exc = exc

    def advance_stage(self, completed: float, detail: str = "") -> None:
        super().advance_stage(completed, detail)
        if self.trigger in detail:
            raise self.exc


def _chunk_runs(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the output file of every ffmpeg run started by the chunk encoder."""
    calls: list[str] = []
    real = resume.run_ffmpeg

    def spy(cmd: list[str], *args: object, **kwargs: object) -> None:
        calls.append(Path(cmd[-1]).name)
        real(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(resume, "run_ffmpeg", spy)
    return calls


@requires_ffmpeg
@pytest.mark.parametrize("cancel", [_Cancel, _Terminate])
def test_cancelled_encode_resumes_from_finished_chunks(
    keyframed_mp4: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: type[BaseException],
) -> None:
    dst = tmp_path / "out" / keyframed_mp4.name
    folder = resume_dir(dst)

    with pytest.raises(cancel):
        compress_file(keyframed_mp4, dst, CHUNKED, InterruptingReporter("chunk 2/", cancel))
    assert (folder / "chunk0000.mp4").is_file()  # first chunk survived the cancel
    assert not list(folder.glob("*.tmp.mp4"))  # the interrupted one was cleaned up
    assert not dst.exists() and not list(dst.parent.glob("*.partial.*"))

    runs = _chunk_runs(monkeypatch)
    result = compress_file(keyframed_mp4, dst, CHUNKED)

    assert result.status is Status.COMPRESSED, result.reason
    assert "chunk0000.tmp.mp4" not in runs  # not encoded again
    assert "chunk0001.tmp.mp4" in runs
    assert video_frames(dst) == video_frames(keyframed_mp4)
    report = verify(keyframed_mp4, dst)
    assert report.ok, report.failures
    assert not folder.exists()  # saved progress is removed once done


@requires_ffmpeg
def test_chunked_output_has_identical_timestamps(keyframed_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "o.mp4"
    assert compress_file(keyframed_mp4, dst, CHUNKED).status is Status.COMPRESSED

    def pts(path: Path) -> list[str]:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        return sorted(out, key=float)

    assert pts(dst) == pts(keyframed_mp4)


@requires_ffmpeg
def test_cancelled_search_reuses_measured_scores(
    keyframed_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opts = Options(
        preset="ultrafast", target_vmaf=60.0, min_savings=0.0, sample_clips=1, chunk_seconds=2.0
    )
    dst = tmp_path / "o.mp4"
    with pytest.raises(_Cancel):
        compress_file(keyframed_mp4, dst, opts, InterruptingReporter("VMAF"))
    saved = ResumeState.load(
        resume_dir(dst), resume.fingerprint(keyframed_mp4, opts.resume_settings())
    )
    first = set(saved.scores)
    assert len(first) == 1

    measured: list[int] = []
    real = pipeline.make_evaluator

    def counting(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        inner = real(*args, **kwargs)  # type: ignore[arg-type]

        def evaluate(crf: int) -> QualityScore:
            measured.append(crf)
            return inner(crf)

        return evaluate

    monkeypatch.setattr(pipeline, "make_evaluator", counting)
    reporter = RecordingReporter()
    result = compress_file(keyframed_mp4, dst, opts, reporter)
    assert result.status is Status.COMPRESSED, result.reason
    assert not first & set(measured)  # the score from the first run was not re-measured
    assert Stage.SEARCH in reporter.stages()


@requires_ffmpeg
def test_changed_settings_discard_saved_chunks(
    keyframed_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = tmp_path / "o.mp4"
    with pytest.raises(_Cancel):
        compress_file(keyframed_mp4, dst, CHUNKED, InterruptingReporter("chunk 2/"))
    runs = _chunk_runs(monkeypatch)
    other = Options(crf=28, preset="ultrafast", min_savings=0.0, chunk_seconds=2.0)
    assert compress_file(keyframed_mp4, dst, other).status is Status.COMPRESSED
    assert "chunk0000.tmp.mp4" in runs  # different CRF: the old chunk was not reused


@requires_ffmpeg
def test_fresh_option_starts_over(
    keyframed_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = tmp_path / "o.mp4"
    with pytest.raises(_Cancel):
        compress_file(keyframed_mp4, dst, CHUNKED, InterruptingReporter("chunk 2/"))
    runs = _chunk_runs(monkeypatch)
    fresh = Options(crf=30, preset="ultrafast", min_savings=0.0, chunk_seconds=2.0, fresh=True)
    assert compress_file(keyframed_mp4, dst, fresh).status is Status.COMPRESSED
    assert "chunk0000.tmp.mp4" in runs


class DetailReporter(RecordingReporter):
    """Also records ``(stage, completed, detail)`` for every progress update."""

    def __init__(self) -> None:
        super().__init__()
        self.stage: Stage | None = None
        self.updates: list[tuple[Stage | None, float, str]] = []

    def start_stage(self, stage: Stage, total: float, detail: str = "") -> None:
        super().start_stage(stage, total, detail)
        self.stage = stage

    def advance_stage(self, completed: float, detail: str = "") -> None:
        super().advance_stage(completed, detail)
        self.updates.append((self.stage, completed, detail))

    def encode_updates(self) -> list[tuple[float, str]]:
        return [(c, d) for s, c, d in self.updates if s is Stage.ENCODE]


@requires_ffmpeg
def test_chunk_frame_mismatch_falls_back_to_a_clean_single_pass(
    keyframed_mp4: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = tmp_path / "o.mp4"
    real_count = resume.video_frames
    # The first chunk is fine; the second comes out wrong, after one chunk already finished.
    monkeypatch.setattr(
        resume, "video_frames", lambda path: real_count(path) if "chunk0000" in path.name else -1
    )
    leftovers_at_fallback: list[list[str]] = []
    real_encode_file = pipeline.encode_file

    def single_pass(*args: object, **kwargs: object) -> None:
        leftovers_at_fallback.append(sorted(p.name for p in resume_dir(dst).glob("chunk*")))
        real_encode_file(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pipeline, "encode_file", single_pass)
    result = compress_file(keyframed_mp4, dst, CHUNKED)

    assert result.status is Status.COMPRESSED, result.reason
    assert leftovers_at_fallback == [[]]  # fell back once, with no stale chunks left over
    assert verify(keyframed_mp4, dst).ok
    assert not resume_dir(dst).exists()


@requires_ffmpeg
def test_encode_progress_never_goes_backwards(keyframed_mp4: Path, tmp_path: Path) -> None:
    reporter = DetailReporter()
    assert compress_file(keyframed_mp4, tmp_path / "o.mp4", CHUNKED, reporter).status is (
        Status.COMPRESSED
    )
    values = [c for c, _ in reporter.encode_updates()]
    assert len({d.split(" · ")[0] for _, d in reporter.encode_updates() if "chunk" in d}) > 1
    assert values == sorted(values) and values[-1] == 1.0


@requires_ffmpeg
def test_resumed_encode_starts_from_the_saved_fraction(keyframed_mp4: Path, tmp_path: Path) -> None:
    dst = tmp_path / "o.mp4"
    with pytest.raises(_Cancel):
        compress_file(keyframed_mp4, dst, CHUNKED, InterruptingReporter("chunk 2/"))
    reporter = DetailReporter()
    assert compress_file(keyframed_mp4, dst, CHUNKED, reporter).status is Status.COMPRESSED
    first_fraction, first_detail = reporter.encode_updates()[0]
    assert first_detail.startswith("resuming: 1/")
    assert 0.0 < first_fraction < 1.0


@requires_ffmpeg
def test_cancel_after_search_skips_the_search_on_resume(
    keyframed_mp4: Path, tmp_path: Path
) -> None:
    opts = Options(
        preset="ultrafast", target_vmaf=60.0, min_savings=0.0, sample_clips=1, chunk_seconds=2.0
    )
    dst = tmp_path / "o.mp4"
    with pytest.raises(_Cancel):
        compress_file(keyframed_mp4, dst, opts, InterruptingReporter("chunk 1/"))
    reporter = RecordingReporter()
    result = compress_file(keyframed_mp4, dst, opts, reporter)
    assert result.status is Status.COMPRESSED, result.reason
    assert Stage.SEARCH not in reporter.stages()  # the saved CRF was reused
    assert result.crf is not None and result.vmaf is not None


def test_chunk_progress_is_offset_by_the_chunks_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Progress inside chunk N starts where chunks 0..N-1 left off (no ffmpeg needed)."""

    def fake_ffmpeg(cmd: list[str], duration: float, on_progress: object = None) -> None:
        Path(cmd[-1]).write_bytes(b"x")  # the "encoded" chunk (or the joined output)
        if callable(on_progress):
            on_progress(0.5, "")
            on_progress(1.0, "")

    monkeypatch.setattr(resume, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(resume, "video_frames", lambda path: 10)
    monkeypatch.setattr(encode, "find_tool", lambda name: name)  # no ffmpeg required
    state = ResumeState.load(tmp_path / ".o.mp4.resume", {"v": 1})
    state.chunks = [Chunk(0, None, 10, 1.0), Chunk(1, 0.9, 10, 2.0), Chunk(2, 2.9, 10, 3.0)]
    video = StreamInfo(0, "video", "h264", pix_fmt="yuv420p")
    info = MediaInfo(Path("in.mp4"), "mp4", 6.0, 1, None, (video,))
    seen: list[float] = []

    resume.encode_chunks(
        Path("in.mp4"),
        tmp_path / "o.mp4",
        info,
        EncodeSettings(),
        state,
        lambda f, d: seen.append(f),
    )

    # Chunks weigh 1/6, 2/6 and 3/6: halfway through chunk 2 is (1 + 1) / 6.
    assert seen == pytest.approx([0.0, 1 / 12, 1 / 6, 2 / 6, 3 / 6, 4.5 / 6, 1.0, 1.0])


def test_prune_stale_keeps_only_the_named_episodes_progress(tmp_path: Path) -> None:
    """Partial files and other episodes' saved progress go; the kept episode's stays."""
    from compress_vid.resume import prune_stale, resume_dir

    season = tmp_path / "Season 1"
    season.mkdir()
    keep, other = season / "02 Episode 2.mp4", season / "01 Episode 1.mp4"
    for dst in (keep, other):
        folder = resume_dir(dst)
        folder.mkdir()
        (folder / "chunk0000.mp4").write_bytes(b"x")
    (season / "03 Episode 3.partial.mp4").write_bytes(b"x")
    done = season / "04 Episode 4.mp4"
    done.write_bytes(b"finished compressed episode")

    removed = prune_stale(tmp_path, keep=keep)

    assert resume_dir(keep).exists() and (resume_dir(keep) / "chunk0000.mp4").exists()
    assert not resume_dir(other).exists()
    assert not (season / "03 Episode 3.partial.mp4").exists()
    assert done.read_bytes() == b"finished compressed episode"  # real outputs are never touched
    assert {p.name for p in removed} == {resume_dir(other).name, "03 Episode 3.partial.mp4"}


def test_prune_stale_without_keep_removes_all_progress_and_tolerates_missing_root(
    tmp_path: Path,
) -> None:
    """With nothing to keep every resume folder goes; a missing tree is not an error."""
    from compress_vid.resume import prune_stale, resume_dir

    dst = tmp_path / "e.mp4"
    resume_dir(dst).mkdir()
    (resume_dir(dst) / "chunk0000.mp4").write_bytes(b"x")
    assert len(prune_stale(tmp_path)) == 1
    assert not resume_dir(dst).exists()
    assert prune_stale(tmp_path / "nope") == []
