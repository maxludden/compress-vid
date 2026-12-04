"""Tests for compress_vid.quality (search logic uses a fake evaluator)."""

from compress_vid.quality import (
    ClipScore,
    QualityScore,
    expected_probes,
    sample_windows,
    search_crf,
)


def _score(vmaf: float, worst: float | None = None) -> QualityScore:
    clips = [ClipScore(0, 8, vmaf)]
    if worst is not None:
        clips.append(ClipScore(10, 8, worst))
    return QualityScore(tuple(clips))


def test_finds_highest_passing_crf() -> None:
    # VMAF falls 1.5 per CRF step from 100 at CRF 14; gate at 95 -> CRF 17 passes (95.5).
    calls: list[int] = []

    def evaluate(crf: int) -> QualityScore:
        calls.append(crf)
        return _score(100 - 1.5 * (crf - 14))

    result = search_crf(evaluate, 14, 26, 95.0, 2.0)
    assert result is not None and result.crf == 17
    assert len(calls) <= expected_probes(14, 26)


def test_returns_none_when_nothing_passes() -> None:
    assert search_crf(lambda crf: _score(80), 14, 26, 95.0, 2.0) is None


def test_worst_clip_can_fail_the_gate() -> None:
    assert not _score(96, worst=90).passes(95.0, 2.0)
    assert _score(96, worst=94).passes(95.0, 2.0)


def test_non_monotonic_still_returns_a_passing_crf() -> None:
    def evaluate(crf: int) -> QualityScore:
        return _score(96 if crf in (14, 15, 22) else 90)

    result = search_crf(evaluate, 14, 26, 95.0, 2.0)
    assert result is not None and result.score.mean >= 95.0


def test_probe_callback_called_per_evaluation() -> None:
    seen: list[int] = []
    search_crf(lambda c: _score(100), 14, 26, 95.0, 2.0, lambda crf, _s: seen.append(crf))
    assert seen and seen[0] == 20


def test_sample_windows_spread_and_short_media() -> None:
    assert sample_windows(5.0, 3, 8.0) == [(0.0, 5.0)]
    w = sample_windows(600.0, 3, 8.0)
    assert [round(s) for s, _ in w] == [146, 296, 446]
