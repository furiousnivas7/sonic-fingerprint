"""Tests for ``evaluation.metrics.posting_stats`` (docs/08 section 4.3; docs/05 section 7.4)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from sonic_fingerprint.evaluation.metrics import PostingStats, posting_stats


def test_posting_stats_on_a_hand_built_library() -> None:
    """Every statistic, worked by hand.

    Hash 1: rows in songs 0, 0, 1 (length 3, two songs). Hash 2: one row in song 0.
    Hash 3: rows in songs 2, 2 (length 2, one song). Lengths sorted: 1, 2, 3.
    """
    hashes = np.array([1, 1, 1, 2, 3, 3], dtype=np.uint32)
    songs = np.array([0, 0, 1, 0, 2, 2], dtype=np.int64)
    assert posting_stats(hashes, songs) == PostingStats(
        n_rows=6,
        n_distinct_hashes=3,
        mean_postings=2.0,
        p50_postings=2,
        p99_postings=3,
        max_postings=3,
        share_hashes_multi_song=pytest.approx(1 / 3),
    )


def test_percentiles_are_nearest_rank_lengths_that_occur() -> None:
    """With 100 hashes of lengths 1..100, p50 = 50 and p99 = 99 (nearest rank, no interpolation)."""
    lengths = np.arange(1, 101)
    hashes = np.repeat(np.arange(100), lengths)
    stats = posting_stats(hashes, np.zeros(len(hashes), dtype=np.int64))
    assert (stats.p50_postings, stats.p99_postings, stats.max_postings) == (50, 99, 100)
    assert stats.share_hashes_multi_song == 0.0
    # Two hashes of lengths 1 and 4: the median is 1 (a length that occurs), not 2.5.
    two = posting_stats(np.array([7, 8, 8, 8, 8]), np.zeros(5, dtype=np.int64))
    assert two.p50_postings == 1


def test_result_does_not_depend_on_row_order() -> None:
    """Shuffling the rows changes nothing."""
    rng = np.random.default_rng(3)
    hashes = rng.integers(0, 50, 1000)
    songs = rng.integers(0, 10, 1000)
    order = rng.permutation(1000)
    assert posting_stats(hashes, songs) == posting_stats(hashes[order], songs[order])


def test_result_is_a_frozen_dataclass_of_plain_numbers() -> None:
    """Immutable, with ``int`` and ``float`` fields (ready for JSON result files)."""
    stats = posting_stats(np.array([5, 5, 6]), np.array([0, 1, 1]))
    with pytest.raises(dataclasses.FrozenInstanceError):
        stats.n_rows = 0  # type: ignore[misc]
    assert all(type(v) in (int, float) for v in dataclasses.astuple(stats))
    assert stats.share_hashes_multi_song == 0.5


@pytest.mark.parametrize(
    ("hashes", "songs", "message"),
    [
        (np.array([], dtype=np.int64), np.array([], dtype=np.int64), "at least one row"),
        (np.array([1, 2]), np.array([0]), "equal length"),
        (np.array([[1, 2]]), np.array([[0, 0]]), "1-d"),
        (np.array([1.0, 2.0]), np.array([0, 0]), "integers"),
    ],
    ids=["empty", "lengths", "2-d", "float"],
)
def test_bad_input_raises_value_error(hashes: np.ndarray, songs: np.ndarray, message: str) -> None:
    """Empty, mismatched, multi-dimensional, or non-integer input is rejected."""
    with pytest.raises(ValueError, match=message):
        posting_stats(hashes, songs)
