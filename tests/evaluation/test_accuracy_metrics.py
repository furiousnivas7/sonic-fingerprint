"""Tests for the accuracy and latency metrics (docs/08 sections 4.1-4.3; T-EV-01, 02, 11)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binomtest

from sonic_fingerprint.evaluation.metrics import (
    HitCounts,
    Outcome,
    QueryRecord,
    classify,
    hit_counts,
    hit_summary,
    latency_summary,
    proportion,
    record_of,
    summarize,
    wilson_interval,
)
from sonic_fingerprint.models import (
    HashHits,
    MatchCandidate,
    MatchDiagnostics,
    MatchStatus,
    RecognitionResult,
)

ACCEPTED = MatchStatus.WEAK_MATCH
REJECTED = MatchStatus.NO_MATCH


def _record(
    truth: int | None,
    best: int | None,
    candidates: tuple[int, ...] = (),
    *,
    offset: int | None = None,
    true_offset: float | None = None,
) -> QueryRecord:
    """A record; ``best`` set means accepted, as ``RecognitionResult.best`` does."""
    if best is not None and not candidates:
        candidates = (best,)
    return QueryRecord(
        truth=truth,
        status=REJECTED if best is None else ACCEPTED,
        best_song_id=best,
        candidate_ids=candidates,
        best_offset_frames=offset,
        true_offset_frames=true_offset,
        best_votes=0,
        runner_up_votes=0,
        n_query_landmarks=0,
    )


# ------------------------------------------------------------------------ T-EV-01 outcomes
def test_classify_covers_the_five_outcomes() -> None:
    assert classify(_record(1, 1)) is Outcome.CORRECT_ACCEPT
    assert classify(_record(1, 2)) is Outcome.WRONG_ACCEPT
    assert classify(_record(1, None, (1,))) is Outcome.MISS
    assert classify(_record(None, 3)) is Outcome.FALSE_ACCEPT
    assert classify(_record(None, None, (3,))) is Outcome.CORRECT_REJECT


def _hand_built_table() -> list[QueryRecord]:
    """Ten known queries (6 CA, 1 WA, 3 M) and ten unknown ones (2 FA, 8 CR)."""
    known = [_record(1, 1)] * 6 + [_record(1, 2)] + [_record(1, None, (1, 2))] * 3
    unknown = [_record(None, 4)] * 2 + [_record(None, None)] * 8
    return known + unknown


def test_t_ev_01_metrics_on_a_hand_built_outcome_table() -> None:
    summary = summarize(_hand_built_table())
    assert summary.n_known == 10
    assert summary.n_unknown == 10
    assert summary.outcomes == {"CA": 6, "WA": 1, "M": 3, "FA": 2, "CR": 8}
    assert summary.recall is not None and (summary.recall.count, summary.recall.n) == (6, 10)
    assert summary.precision is not None
    assert (summary.precision.count, summary.precision.n) == (6, 9)  # CA / (CA + WA + FA)
    assert summary.false_accept_rate is not None
    assert summary.false_accept_rate.value == pytest.approx(0.2)
    assert summary.misidentification_rate is not None
    assert summary.misidentification_rate.value == pytest.approx(0.1)
    assert summary.miss_rate is not None and summary.miss_rate.value == pytest.approx(0.3)


def test_t_ev_01_rates_without_a_denominator_are_none() -> None:
    known_only = summarize([_record(1, None, (2,))])
    assert known_only.false_accept_rate is None
    assert known_only.precision is None  # nothing accepted
    unknown_only = summarize([_record(None, None)])
    assert unknown_only.recall is None
    assert unknown_only.top1 is None
    empty = summarize([])
    assert (empty.n_known, empty.n_unknown) == (0, 0)


# ------------------------------------------------------------------------ T-EV-02 top-k, Wilson
def test_t_ev_02_top1_and_top5_ignore_the_status() -> None:
    records = [
        _record(1, None, (1, 2)),  # rejected, but rank 1 is right: counts for top-1
        _record(1, 2, (2, 3, 4, 5, 1)),  # truth at rank 5
        _record(1, 2, (2, 3, 4, 5, 6, 1)),  # truth at rank 6: neither
        _record(1, None, ()),  # no candidates at all
        _record(None, None, (1,)),  # unknown queries do not count
    ]
    summary = summarize(records)
    assert summary.top1 is not None and (summary.top1.count, summary.top1.n) == (1, 4)
    assert summary.top5 is not None and (summary.top5.count, summary.top5.n) == (2, 4)


@pytest.mark.parametrize(
    ("k", "n", "low", "high"),
    [
        (0, 10, 0.0, 0.27753),  # upper bound z^2 / (n + z^2)
        (5, 10, 0.23659, 0.76341),
        (10, 10, 0.72247, 1.0),
        (81, 263, 0.25529, 0.36621),
        (1, 1, 0.20655, 1.0),
    ],
)
def test_t_ev_02_wilson_interval_values(k: int, n: int, low: float, high: float) -> None:
    got = wilson_interval(k, n)
    assert got == pytest.approx((low, high), abs=5e-5)


@pytest.mark.parametrize("n", [1, 2, 7, 50, 263, 1000])
def test_wilson_interval_matches_scipy(n: int) -> None:
    for k in sorted({0, 1, n // 3, n // 2, n - 1, n}):
        expected = binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        assert wilson_interval(k, n) == pytest.approx((expected.low, expected.high), abs=1e-9)


def test_wilson_interval_is_inside_zero_one_and_contains_the_estimate() -> None:
    for n in (1, 2, 7, 50, 1000):
        for k in range(0, n + 1, max(1, n // 7)):
            low, high = wilson_interval(k, n)
            assert 0.0 <= low <= k / n <= high <= 1.0


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 5), (6, 5)])
def test_wilson_interval_rejects_bad_counts(k: int, n: int) -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(k, n)


def test_proportion_carries_count_n_value_and_interval() -> None:
    share = proportion(3, 4)
    assert share is not None
    assert (share.count, share.n, share.value) == (3, 4, 0.75)
    assert share.ci95 == wilson_interval(3, 4)
    assert proportion(0, 0) is None


def test_offset_error_uses_correct_accepts_only() -> None:
    records = [
        _record(1, 1, offset=100, true_offset=99.5),  # 0.5
        _record(1, 1, offset=50, true_offset=52.0),  # 2.0
        _record(1, 1, offset=10, true_offset=10.25),  # 0.25
        _record(1, 2, offset=900, true_offset=0.0),  # wrong accept: ignored
    ]
    summary = summarize(records)
    assert summary.offset_error_median == pytest.approx(0.5)
    assert summary.offset_error_p95 == pytest.approx(2.0)
    assert summarize([_record(1, None)]).offset_error_median is None


# ------------------------------------------------------------------------ T-EV-11 latency
def test_t_ev_11_latency_percentiles_by_nearest_rank() -> None:
    summary = latency_summary([5.0, 1.0, 3.0, 2.0, 4.0])
    assert (summary.n, summary.median, summary.p95, summary.min, summary.max) == (
        5,
        3.0,
        5.0,
        1.0,
        5.0,
    )
    even = latency_summary([4.0, 1.0, 3.0, 2.0])
    assert even.median == 2.0  # the lower middle value: one that was measured


def test_t_ev_11_p95_of_a_hundred_runs_is_the_95th_value() -> None:
    values = list(np.random.default_rng(0).permutation(np.arange(1.0, 101.0)))
    summary = latency_summary(values)
    assert summary.p95 == 95.0
    assert summary.median == 50.0


@pytest.mark.parametrize("values", [[], [1.0, math.nan], [math.inf]])
def test_latency_summary_rejects_bad_values(values: list[float]) -> None:
    with pytest.raises(ValueError, match="latency"):
        latency_summary(values)


# ------------------------------------------------------------------------ hit statistics
def _hits(song_ids: list[int]) -> HashHits:
    ids = np.asarray(song_ids, dtype=np.int64)
    return HashHits(np.arange(ids.size, dtype=np.int64), ids, np.zeros(ids.size, dtype=np.int64))


def test_hit_statistics_pool_ratios_of_sums() -> None:
    first = hit_counts(_hits([1, 1, 1, 2]), truth=1, query_hashes=4)  # 3 truth, 1 other
    second = hit_counts(_hits([3, 3, 1]), truth=1, query_hashes=6)  # 1 truth, 2 other
    assert first == HitCounts(3, 1, 4)
    assert second == HitCounts(1, 2, 6)
    summary = hit_summary([first, second])
    assert summary.false_hits_per_query_hash == pytest.approx(3 / 10)
    assert summary.hit_precision == pytest.approx(4 / 7)
    nothing = hit_summary([])
    assert (nothing.false_hits_per_query_hash, nothing.hit_precision) == (None, None)


# ------------------------------------------------------------------------ record_of
def _result(status: MatchStatus, best_id: int | None, ids: tuple[int, ...]) -> RecognitionResult:
    def candidate(song_id: int) -> MatchCandidate:
        return MatchCandidate(song_id, "t", "a", 30, 25, 77, 1.79, 0.0)

    candidates = tuple(candidate(song_id) for song_id in ids)
    best = None if best_id is None else candidate(best_id)
    diagnostics = MatchDiagnostics(40, 38, 120, 3, 30, 4, 7.5, "weak", {"total": 9.0})
    return RecognitionResult(status, best, candidates, diagnostics, 5.0, "abc")


def test_record_of_keeps_what_the_metrics_need() -> None:
    record = record_of(_result(MatchStatus.WEAK_MATCH, 7, (7, 3)), truth=7, true_offset_frames=76.6)
    assert record.best_song_id == 7
    assert record.candidate_ids == (7, 3)
    assert record.best_offset_frames == 77
    assert (record.best_votes, record.runner_up_votes, record.n_query_landmarks) == (30, 4, 40)
    assert record.timings_ms == {"total": 9.0}
    assert classify(record) is Outcome.CORRECT_ACCEPT
    rejected = record_of(
        _result(MatchStatus.NO_MATCH, None, (3,)), truth=None, true_offset_frames=None
    )
    assert rejected.best_song_id is None and rejected.best_offset_frames is None
    assert classify(rejected) is Outcome.CORRECT_REJECT
