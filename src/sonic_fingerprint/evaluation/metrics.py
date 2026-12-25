"""Evaluation metrics (docs/08 section 4).

Phase 06 adds :func:`posting_stats`, the index statistics of docs/08 section 4.3 that
measure hash "collisions" (docs/05 section 7.4). The two query-based statistics of that
table, and accuracy, precision, recall, FAR, and Wilson intervals, follow in Phase 10.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

P50 = 50.0  # median
P99 = 99.0  # the tail of the posting-list lengths (docs/08 section 4.3)
MULTI_SONG = 2  # a hash in this many songs or more is shared between songs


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
