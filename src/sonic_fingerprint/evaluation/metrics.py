"""Evaluation metrics (docs/08 section 4; docs/07 sections 4.7 and 4.10).

:func:`posting_stats` (Phase 06) measures how hashes spread over a library: the hash
"collision" statistics of docs/08 section 4.3. Phase 10 adds the per-query outcome classes,
accuracy, precision, recall, false-accept rate with 95 % Wilson intervals, offset error,
latency percentiles, and the two query-based hit statistics.

Every proportion carries its count and ``n``; a difference smaller than the interval is
not an improvement (docs/08 section 4.2). The confidence score of a match is a heuristic,
not a probability, and nothing here treats it as one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.models import HashHits, MatchStatus, RecognitionResult

P50 = 50.0  # median
P99 = 99.0  # the tail of the posting-list lengths (docs/08 section 4.3)
MULTI_SONG = 2  # a hash in this many songs or more is shared between songs
P95 = 95.0  # latency and offset-error tail (docs/08 section 4.2)
TOP_K = 5  # top-5 accuracy (docs/08 section 4.2)
Z_95 = 1.959963984540054
"""Standard-normal quantile for a two-sided 95 % interval: ``Phi^-1(0.975)``."""

MSG_BAD_COUNTS = "need 0 <= successes <= n and n >= 1, got successes={k}, n={n}"
MSG_NO_VALUES = "a latency summary needs at least one finite value"
MSG_NOT_FINITE = "latency values must be finite, got {values!r}"


@dataclass(frozen=True, slots=True)
class PostingStats:
    """How hashes spread across a library's fingerprint rows (docs/08 section 4.3).

    A *posting list* is the set of rows that share one hash. Long lists make lookups
    slow and weaken a hash's evidence for any one song.

    Attributes:
        n_rows: Fingerprint rows, one per ``(song, hash, anchor_frame)`` landmark.
        n_distinct_hashes: Distinct hash values.
        mean_postings: ``n_rows / n_distinct_hashes``.
        p50_postings: Median posting-list length (nearest rank).
        p99_postings: 99th-percentile posting-list length (nearest rank).
        max_postings: Longest posting list.
        share_hashes_multi_song: Fraction of distinct hashes that occur in two or more
            songs, in ``[0, 1]``.
    """

    n_rows: int
    n_distinct_hashes: int
    mean_postings: float
    p50_postings: int
    p99_postings: int
    max_postings: int
    share_hashes_multi_song: float


def posting_stats(
    hashes: npt.NDArray[np.integer], song_ids: npt.NDArray[np.integer]
) -> PostingStats:
    """Summarise posting-list lengths of a set of fingerprint rows.

    Args:
        hashes: ``(n_rows,)`` integer array; the hash of each row.
        song_ids: ``(n_rows,)`` integer array; the song each row belongs to.

    Returns:
        The summary. Percentiles use the nearest-rank (inverted CDF) method, so they are
        lengths that actually occur.

    Raises:
        ValueError: The arrays are empty, not one-dimensional, differ in length, or are
            not of an integer dtype.
    """
    h = np.asarray(hashes)
    s = np.asarray(song_ids)
    if h.ndim != 1 or s.ndim != 1 or len(h) != len(s):
        raise ValueError(
            f"hashes and song_ids must be 1-d of equal length, got {h.shape} and {s.shape}"
        )
    if not (np.issubdtype(h.dtype, np.integer) and np.issubdtype(s.dtype, np.integer)):
        raise ValueError(f"hashes and song_ids must be integers, got {h.dtype} and {s.dtype}")
    if len(h) == 0:
        raise ValueError("posting statistics need at least one row")

    distinct, lengths = np.unique(h, return_counts=True)
    pairs = np.unique(np.stack([h.astype(np.int64), s.astype(np.int64)]), axis=1)
    _, songs_per_hash = np.unique(pairs[0], return_counts=True)
    return PostingStats(
        n_rows=len(h),
        n_distinct_hashes=len(distinct),
        mean_postings=len(h) / len(distinct),
        p50_postings=int(np.percentile(lengths, P50, method="inverted_cdf")),
        p99_postings=int(np.percentile(lengths, P99, method="inverted_cdf")),
        max_postings=int(np.max(lengths)),
        share_hashes_multi_song=float(
            np.count_nonzero(songs_per_hash >= MULTI_SONG) / len(distinct)
        ),
    )


# ---------------------------------------------------------------------- outcomes
class Outcome(str, Enum):  # noqa: UP042  (matches MatchStatus, docs/07 section 3)
    """Outcome class of one query (docs/08 section 4.1)."""

    CORRECT_ACCEPT = "CA"
    WRONG_ACCEPT = "WA"
    MISS = "M"
    FALSE_ACCEPT = "FA"
    CORRECT_REJECT = "CR"


@dataclass(frozen=True, slots=True)
class QueryRecord:
    """What the evaluation keeps of one identified query.

    Attributes:
        truth: Song id of the true song; ``None`` for an unknown query.
        status: Status of the result.
        best_song_id: Song id of ``result.best``, or ``None``.
        candidate_ids: Song ids of the ranked candidates, best first.
        best_offset_frames: Offset of ``result.best`` in frames, or ``None``.
        true_offset_frames: Where the excerpt starts in the reference, in frames
            (fractional); ``None`` for unknown queries.
        best_votes: Votes of the rank-1 candidate (0 if none).
        runner_up_votes: Votes of the rank-2 candidate (0 if none).
        n_query_landmarks: Landmarks in the query fingerprint.
        timings_ms: Stage timings of the identification.
    """

    truth: int | None
    status: MatchStatus
    best_song_id: int | None
    candidate_ids: tuple[int, ...]
    best_offset_frames: int | None
    true_offset_frames: float | None
    best_votes: int
    runner_up_votes: int
    n_query_landmarks: int
    timings_ms: dict[str, float] = field(default_factory=dict)


def record_of(
    result: RecognitionResult, truth: int | None, true_offset_frames: float | None
) -> QueryRecord:
    """Keep the parts of ``result`` that the metrics need.

    Args:
        result: The identification result.
        truth: True song id; ``None`` for an unknown query.
        true_offset_frames: Excerpt start in the reference, in frames; ``None`` if unknown.

    Returns:
        The record.
    """
    best = result.best
    return QueryRecord(
        truth=truth,
        status=result.status,
        best_song_id=None if best is None else best.song_id,
        candidate_ids=tuple(candidate.song_id for candidate in result.candidates),
        best_offset_frames=None if best is None else best.offset_frames,
        true_offset_frames=true_offset_frames,
        best_votes=result.diagnostics.best_votes,
        runner_up_votes=result.diagnostics.runner_up_votes,
        n_query_landmarks=result.diagnostics.n_query_landmarks,
        timings_ms=dict(result.diagnostics.timings_ms),
    )


def classify(record: QueryRecord) -> Outcome:
    """Outcome class of one query (docs/08 section 4.1): accepted means ``best`` is set."""
    accepted = record.best_song_id is not None
    if record.truth is None:
        return Outcome.FALSE_ACCEPT if accepted else Outcome.CORRECT_REJECT
    if not accepted:
        return Outcome.MISS
    if record.best_song_id == record.truth:
        return Outcome.CORRECT_ACCEPT
    return Outcome.WRONG_ACCEPT


# ---------------------------------------------------------------------- proportions
def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a proportion (docs/08 section 4.2).

    ``(p + z^2/2n -/+ z * sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)`` with ``p = k/n``. Unlike
    the normal approximation it stays inside ``[0, 1]`` and is not zero-width at 0 or n.

    Args:
        successes: ``k``, with ``0 <= k <= n``.
        n: Number of trials, at least 1.
        z: Normal quantile; :data:`Z_95` for 95 %.

    Returns:
        ``(low, high)``, clipped to ``[0, 1]``.

    Raises:
        ValueError: ``n < 1`` or ``k`` outside ``[0, n]``.
    """
    if n < 1 or not 0 <= successes <= n:
        raise ValueError(MSG_BAD_COUNTS.format(k=successes, n=n))
    p = successes / n
    z2 = z * z
    centre = p + z2 / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    scale = 1 + z2 / n
    low = 0.0 if successes == 0 else max(0.0, (centre - spread) / scale)  # exact limits,
    high = 1.0 if successes == n else min(1.0, (centre + spread) / scale)  # free of rounding
    return low, high


@dataclass(frozen=True, slots=True)
class Proportion:
    """A proportion with its count and 95 % Wilson interval.

    Attributes:
        count: Successes.
        n: Trials.
        value: ``count / n``.
        ci95: Wilson score interval ``(low, high)``.
    """

    count: int
    n: int
    value: float
    ci95: tuple[float, float]


def proportion(count: int, n: int) -> Proportion | None:
    """``count / n`` with its interval; ``None`` when ``n`` is 0 (nothing to measure)."""
    if n == 0:
        return None
    return Proportion(count, n, count / n, wilson_interval(count, n))


@dataclass(frozen=True, slots=True)
class AccuracySummary:
    """The metrics of docs/08 section 4.2 over a set of queries.

    A proportion is ``None`` when its denominator is 0 (e.g. precision with no accepts).

    Attributes:
        n_known: Queries whose song is in the library.
        n_unknown: Queries whose song is not.
        outcomes: Count of each :class:`Outcome` value (``"CA"``, ``"WA"``, ...).
        top1: Rank-1 candidate is the truth, regardless of status, over known queries.
        top5: Truth among the first five candidates, over known queries.
        recall: CA / known (the identification rate).
        precision: CA / (CA + WA + FA).
        false_accept_rate: FA / unknown.
        misidentification_rate: WA / known.
        miss_rate: M / known.
        offset_error_median: Median ``|offset - true start|`` in frames over CA, or ``None``.
        offset_error_p95: 95th percentile of the same (nearest rank), or ``None``.
    """

    n_known: int
    n_unknown: int
    outcomes: dict[str, int]
    top1: Proportion | None
    top5: Proportion | None
    recall: Proportion | None
    precision: Proportion | None
    false_accept_rate: Proportion | None
    misidentification_rate: Proportion | None
    miss_rate: Proportion | None
    offset_error_median: float | None
    offset_error_p95: float | None


def summarize(records: Iterable[QueryRecord]) -> AccuracySummary:
    """Compute every docs/08 section 4.2 proportion over ``records``.

    Args:
        records: Query records, known and unknown mixed.

    Returns:
        The summary.
    """
    counts = dict.fromkeys((outcome.value for outcome in Outcome), 0)
    n_known = n_unknown = top1 = top5 = 0
    offset_errors: list[float] = []
    for record in records:
        outcome = classify(record)
        counts[outcome.value] += 1
        if record.truth is None:
            n_unknown += 1
            continue
        n_known += 1
        top1 += record.candidate_ids[:1] == (record.truth,)
        top5 += record.truth in record.candidate_ids[:TOP_K]
        if (
            outcome is Outcome.CORRECT_ACCEPT
            and record.best_offset_frames is not None
            and record.true_offset_frames is not None
        ):
            offset_errors.append(abs(record.best_offset_frames - record.true_offset_frames))
    ca, wa = counts[Outcome.CORRECT_ACCEPT.value], counts[Outcome.WRONG_ACCEPT.value]
    fa = counts[Outcome.FALSE_ACCEPT.value]
    errors = np.asarray(offset_errors)
    return AccuracySummary(
        n_known=n_known,
        n_unknown=n_unknown,
        outcomes=counts,
        top1=proportion(top1, n_known),
        top5=proportion(top5, n_known),
        recall=proportion(ca, n_known),
        precision=proportion(ca, ca + wa + fa),
        false_accept_rate=proportion(fa, n_unknown),
        misidentification_rate=proportion(wa, n_known),
        miss_rate=proportion(counts[Outcome.MISS.value], n_known),
        offset_error_median=float(np.median(errors)) if errors.size else None,
        offset_error_p95=(
            float(np.percentile(errors, P95, method="inverted_cdf")) if errors.size else None
        ),
    )


# ---------------------------------------------------------------------- latency
@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Distribution of a timing in milliseconds (docs/08 section 8).

    Attributes:
        n: Number of timed runs.
        median: Median (nearest rank, so a value that occurred).
        p95: 95th percentile (nearest rank).
        min: Fastest run.
        max: Slowest run.
    """

    n: int
    median: float
    p95: float
    min: float
    max: float


def latency_summary(values_ms: Sequence[float]) -> LatencySummary:
    """Median, p95, min and max of timings; percentiles by nearest rank (T-EV-11).

    Nearest rank (numpy ``"inverted_cdf"``) returns a value that was measured: for an even
    count the median is the lower of the two middle values.

    Args:
        values_ms: Timings in milliseconds.

    Returns:
        The summary.

    Raises:
        ValueError: No values, or a value is not finite.
    """
    values = np.asarray(values_ms, dtype=np.float64)
    if values.size == 0:
        raise ValueError(MSG_NO_VALUES)
    if not np.all(np.isfinite(values)):
        raise ValueError(MSG_NOT_FINITE.format(values=list(values_ms)))
    return LatencySummary(
        n=int(values.size),
        median=float(np.percentile(values, P50, method="inverted_cdf")),
        p95=float(np.percentile(values, P95, method="inverted_cdf")),
        min=float(np.min(values)),
        max=float(np.max(values)),
    )


# ---------------------------------------------------------------------- hit statistics
@dataclass(frozen=True, slots=True)
class HitCounts:
    """Hash hits of one known query, split by song (docs/08 section 4.3).

    Attributes:
        truth_hits: Hits on rows of the true song.
        other_hits: Hits on rows of every other song.
        query_hashes: Distinct hashes in the query.
    """

    truth_hits: int
    other_hits: int
    query_hashes: int


def hit_counts(hits: HashHits, truth: int, query_hashes: int) -> HitCounts:
    """Split one known query's lookup result into hits on the truth and on other songs."""
    on_truth = int(np.count_nonzero(np.asarray(hits.song_ids) == truth))
    return HitCounts(on_truth, len(hits.song_ids) - on_truth, query_hashes)


@dataclass(frozen=True, slots=True)
class HitSummary:
    """The two query-based index statistics of docs/08 section 4.3.

    Attributes:
        false_hits_per_query_hash: Hits on other songs / distinct query hashes, summed over
            queries; ``None`` without query hashes.
        hit_precision: Hits on the truth / all hits; ``None`` without hits.
    """

    false_hits_per_query_hash: float | None
    hit_precision: float | None


def hit_summary(counts: Iterable[HitCounts]) -> HitSummary:
    """Pool :class:`HitCounts` over queries (ratios of sums, not means of ratios)."""
    truth = other = hashes = 0
    for count in counts:
        truth += count.truth_hits
        other += count.other_hits
        hashes += count.query_hashes
    return HitSummary(
        false_hits_per_query_hash=other / hashes if hashes else None,
        hit_precision=truth / (truth + other) if truth + other else None,
    )
