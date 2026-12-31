"""``SongMatcher``: lookup, offset voting, ranking, decision.

Implements docs/05 sections 9-10 and the docs/07 section 8 contract.

The matcher reads stored rows only through the ``HashIndex`` and ``SongCatalog`` Protocols
(docs/02 section 2.1), so it does no I/O of its own and never imports the database package.
``InMemoryIndex`` implements both Protocols over fingerprints held in memory, for tests and
for evaluation sweeps that should not touch SQLite.

The confidence score is a heuristic ranking aid, **not a probability** (docs/05 section 10.3).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.config import MAX_HASH_BITS, FingerprintConfig, MatchingConfig
from sonic_fingerprint.errors import ConfigMismatchError
from sonic_fingerprint.models import (
    Fingerprint,
    HashHits,
    HashIndex,
    MatchCandidate,
    MatchDiagnostics,
    MatchStatus,
    RecognitionResult,
    Song,
    SongCatalog,
)

log = logging.getLogger(__name__)

_MS_PER_S = 1000.0

REASON_INSUFFICIENT_LANDMARKS = "insufficient_landmarks"
REASON_NO_HASH_HITS = "no_hash_hits"
REASON_BELOW_MIN_VOTES = "below_min_votes"
REASON_AMBIGUOUS = "ambiguous_candidates"
REASON_STRONG = "strong"
REASON_WEAK = "weak"

STORED_HASH_LIMIT = 1 << MAX_HASH_BITS
"""Stored hashes satisfy ``0 <= hash < 2**31`` (docs/05 section 7.2)."""

MSG_CONFIG_MISMATCH = (
    "fingerprint has config_id {fingerprint_config_id}, but the matcher uses "
    "{active_config_id}; fingerprints from different configurations cannot be compared"
)
MSG_BAD_HASH_DTYPE = "hashes must be an integer array, got dtype {dtype}"
MSG_BAD_HASH_SHAPE = "hashes must be a 1-D array, got shape {shape}"
MSG_DUPLICATE_SONG = "song id {song_id} appears more than once"


@dataclass(frozen=True, slots=True)
class Pairs:
    """Query landmarks paired with stored rows of the same hash (docs/05 section 9.2 step 2).

    Attributes:
        song_ids: ``int64`` array ``(m,)``: the stored row's song.
        offsets: ``int64`` array ``(m,)``: ``ref_frame - query_frame``.
        query_index: ``int64`` array ``(m,)``: index of the query landmark.
    """

    song_ids: npt.NDArray[np.int64]
    offsets: npt.NDArray[np.int64]
    query_index: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class SongVote:
    """The vote of one song (docs/05 section 9.2 step 3).

    Attributes:
        song_id: The song.
        votes: Pairs inside the best offset window.
        offset_frames: Mode of the offsets in that window (ties: smallest offset).
        unique_landmarks: Distinct query landmarks in that window.
    """

    song_id: int
    votes: int
    offset_frames: int
    unique_landmarks: int


# ------------------------------------------------------------------ pure steps
def pair_hits(fingerprint: Fingerprint, hits: HashHits) -> Pairs:
    """Pair every query landmark with every stored row of the same hash.

    Args:
        fingerprint: The query fingerprint.
        hits: Stored rows, sorted by hash (the ``HashIndex`` post-condition).

    Returns:
        One entry per ``(query landmark, stored row)`` with equal hashes, grouped by query
        landmark in order.
    """
    query_hashes = fingerprint.hashes.astype(np.int64)
    lo = np.searchsorted(hits.hashes, query_hashes, side="left")
    hi = np.searchsorted(hits.hashes, query_hashes, side="right")
    counts = hi - lo
    total = int(counts.sum())
    query_index = np.repeat(np.arange(len(fingerprint), dtype=np.int64), counts)
    first_of_group = np.repeat(np.cumsum(counts) - counts, counts)
    rows = np.repeat(lo, counts) + (np.arange(total, dtype=np.int64) - first_of_group)
    query_frames = fingerprint.anchor_frames.astype(np.int64)[query_index]
    return Pairs(
        song_ids=hits.song_ids[rows].astype(np.int64),
        offsets=(hits.anchor_frames[rows] - query_frames).astype(np.int64),
        query_index=query_index,
    )


def vote(
    offsets: npt.NDArray[np.int64], query_index: npt.NDArray[np.int64], tolerance: int
) -> tuple[int, int, int]:
    """Windowed offset vote for one song (docs/05 section 9.2 step 3).

    The window ``[d, d + 2 * tolerance]`` holding the most offsets wins; ties go to the
    smallest start ``d``.

    Args:
        offsets: Offsets of the song's pairs; at least one.
        query_index: Query landmark of each pair.
        tolerance: Half-width ``w`` of the window (``offset_tolerance_frames``).

    Returns:
        ``(votes, offset_frames, unique_landmarks)``: the window's size, the mode of its
        offsets (ties: smallest), and the number of distinct query landmarks in it.
    """
    order = np.argsort(offsets, kind="stable")
    sorted_offsets, sorted_query = offsets[order], query_index[order]
    width = 2 * tolerance + 1
    ends = np.searchsorted(sorted_offsets, sorted_offsets + width - 1, side="right")
    counts = ends - np.arange(len(sorted_offsets))
    start = int(np.argmax(counts))
    stop = start + int(counts[start])
    values, value_counts = np.unique(sorted_offsets[start:stop], return_counts=True)
    mode = int(values[int(np.argmax(value_counts))])
    return int(counts[start]), mode, int(np.unique(sorted_query[start:stop]).size)


def vote_by_song(pairs: Pairs, tolerance: int) -> list[SongVote]:
    """Vote for every song that has at least one pair, ranked by ``(-votes, song_id)``.

    Args:
        pairs: Output of :func:`pair_hits`.
        tolerance: Half-width of the offset window.

    Returns:
        One :class:`SongVote` per candidate song, best first.
    """
    if pairs.song_ids.size == 0:
        return []
    order = np.argsort(pairs.song_ids, kind="stable")
    song_ids = pairs.song_ids[order]
    offsets, query_index = pairs.offsets[order], pairs.query_index[order]
    starts = np.flatnonzero(np.r_[True, song_ids[1:] != song_ids[:-1]])
    stops = np.r_[starts[1:], song_ids.size]
    votes = []
    for begin, end in zip(starts.tolist(), stops.tolist(), strict=True):
        n, offset, unique = vote(offsets[begin:end], query_index[begin:end], tolerance)
        votes.append(SongVote(int(song_ids[begin]), n, offset, unique))
    votes.sort(key=lambda v: (-v.votes, v.song_id))
    return votes


def decide(
    n_landmarks: int, ranked: Sequence[SongVote], config: MatchingConfig
) -> tuple[MatchStatus, str]:
    """Apply the status rule of docs/05 section 10.2, top to bottom.

    Args:
        n_landmarks: Landmarks in the query fingerprint.
        ranked: Song votes, best first.
        config: Thresholds.

    Returns:
        The status and the ``diagnostics.reason``.
    """
    if n_landmarks == 0:
        return MatchStatus.NO_MATCH, REASON_INSUFFICIENT_LANDMARKS
    if not ranked:
        return MatchStatus.NO_MATCH, REASON_NO_HASH_HITS
    best = ranked[0].votes
    runner_up = ranked[1].votes if len(ranked) > 1 else 0
    if best < config.min_votes:
        return MatchStatus.NO_MATCH, REASON_BELOW_MIN_VOTES
    if best / max(runner_up, 1) < config.min_ratio:
        return MatchStatus.NO_MATCH, REASON_AMBIGUOUS
    if best >= config.strong_votes:
        return MatchStatus.STRONG_MATCH, REASON_STRONG
    return MatchStatus.WEAK_MATCH, REASON_WEAK


def confidence_score(best: int, runner_up: int, strong_votes: int) -> float:
    """Heuristic confidence of an accepted match: **not a probability** (docs/05 section 10.3).

    ``(1 - runner_up / best) * min(1, best / strong_votes)``, clipped to ``[0, 1]``.

    Args:
        best: Votes of the best candidate.
        runner_up: Votes of the second candidate (0 if none).
        strong_votes: The strong-match threshold.

    Returns:
        A score in ``[0, 1]``; 0 when ``best`` is 0.
    """
    if best <= 0:
        return 0.0
    margin = 1.0 - runner_up / best
    evidence = min(1.0, best / strong_votes)
    return float(min(1.0, max(0.0, margin * evidence)))


# ------------------------------------------------------------------ matcher
class SongMatcher:
    """Identify a query fingerprint against a ``HashIndex`` (docs/07 section 8).

    Deterministic and free of I/O beyond ``index.lookup`` and ``catalog.get_songs``.

    Args:
        index: Source of stored rows.
        catalog: Source of song titles and artists.
        config: Matching and decision parameters.
        fingerprint_config: The configuration fingerprints must have been made with; its hop
            and sample rate convert offsets to seconds.
    """

    def __init__(
        self,
        index: HashIndex,
        catalog: SongCatalog,
        config: MatchingConfig,
        fingerprint_config: FingerprintConfig,
    ) -> None:
        """Store the collaborators; no work is done until a query is given."""
        self._index = index
        self._catalog = catalog
        self._config = config
        self._fingerprint_config = fingerprint_config

    def identify(self, fingerprint: Fingerprint) -> RecognitionResult:
        """Identify one query (docs/05 sections 9-10).

        Songs the catalogue no longer knows (removed after the lookup) are dropped before
        the decision, so ``best`` always names a stored song.

        Args:
            fingerprint: The query fingerprint. An empty one gives ``NO_MATCH`` with reason
                ``insufficient_landmarks``; it does not raise.

        Returns:
            The result: candidates sorted by ``(-votes, song_id)``, at most ``top_k``;
            ``best`` is ``None`` if and only if the status is ``NO_MATCH``; only ``best``
            has a non-zero ``confidence_score``; ``diagnostics.timings_ms`` has the keys
            ``lookup`` and ``voting``.

        Raises:
            ConfigMismatchError: ``fingerprint.config_id`` differs from the matcher's.
        """
        active = self._fingerprint_config.config_id
        if fingerprint.config_id != active:
            raise ConfigMismatchError(
                MSG_CONFIG_MISMATCH.format(
                    fingerprint_config_id=fingerprint.config_id, active_config_id=active
                ),
                db_config_id=fingerprint.config_id,
                active_config_id=active,
            )
        unique_hashes = np.unique(fingerprint.hashes).astype(np.int64)
        started = time.perf_counter()
        hits = self._index.lookup(unique_hashes)
        looked_up = time.perf_counter()
        ranked = vote_by_song(pair_hits(fingerprint, hits), self._config.offset_tolerance_frames)
        songs = self._catalog.get_songs([v.song_id for v in ranked])
        missing = [v.song_id for v in ranked if v.song_id not in songs]
        if missing:
            log.warning("candidate song ids %s are no longer in the catalogue", missing)
            ranked = [v for v in ranked if v.song_id in songs]
        status, reason = decide(len(fingerprint), ranked, self._config)
        best_votes = ranked[0].votes if ranked else 0
        runner_up = ranked[1].votes if len(ranked) > 1 else 0
        accepted = status is not MatchStatus.NO_MATCH
        candidates = tuple(
            self._candidate(
                entry,
                songs[entry.song_id],
                confidence_score(best_votes, runner_up, self._config.strong_votes)
                if accepted and rank == 0
                else 0.0,
            )
            for rank, entry in enumerate(ranked[: self._config.top_k])
        )
        voted = time.perf_counter()

        diagnostics = MatchDiagnostics(
            n_query_landmarks=len(fingerprint),
            n_unique_query_hashes=int(unique_hashes.size),
            n_hash_hits=int(hits.hashes.size),
            n_candidate_songs=len(ranked),
            best_votes=best_votes,
            runner_up_votes=runner_up,
            vote_ratio=best_votes / max(runner_up, 1),
            reason=reason,
            timings_ms={
                "lookup": (looked_up - started) * _MS_PER_S,
                "voting": (voted - looked_up) * _MS_PER_S,
            },
        )
        log.debug(
            "identify: %s (%s), %d landmarks, %d hits, %d candidate songs, votes %d vs %d",
            status.value,
            reason,
            len(fingerprint),
            hits.hashes.size,
            len(ranked),
            best_votes,
            runner_up,
        )
        return RecognitionResult(
            status=status,
            best=candidates[0] if accepted else None,
            candidates=candidates,
            diagnostics=diagnostics,
            query_duration_s=fingerprint.duration_s,
            config_id=active,
        )

    def _candidate(self, entry: SongVote, song: Song, score: float) -> MatchCandidate:
        """Combine a song's vote with its metadata."""
        seconds_per_frame = (
            self._fingerprint_config.hop_length / self._fingerprint_config.sample_rate
        )
        return MatchCandidate(
            song_id=entry.song_id,
            title=song.title,
            artist=song.artist,
            votes=entry.votes,
            unique_landmarks=entry.unique_landmarks,
            offset_frames=entry.offset_frames,
            offset_seconds=entry.offset_frames * seconds_per_frame,
            confidence_score=score,
        )


# ------------------------------------------------------------------ in-memory index
class InMemoryIndex:
    """``HashIndex`` and ``SongCatalog`` over fingerprints held in memory (docs/07 section 5).

    Returns exactly what ``FingerprintRepository`` returns for the same songs (T-MT-12).

    Args:
        entries: ``(song, fingerprint)`` pairs; song ids must be distinct.

    Raises:
        ValueError: A song id appears twice.
    """

    def __init__(self, entries: Sequence[tuple[Song, Fingerprint]]) -> None:
        """Index every landmark of every entry."""
        self._songs: dict[int, Song] = {}
        columns: list[npt.NDArray[np.int64]] = []
        for song, fingerprint in entries:
            if song.id in self._songs:
                raise ValueError(MSG_DUPLICATE_SONG.format(song_id=song.id))
            self._songs[song.id] = song
            columns.append(
                np.stack(
                    [
                        fingerprint.hashes.astype(np.int64),
                        np.full(len(fingerprint), song.id, dtype=np.int64),
                        fingerprint.anchor_frames.astype(np.int64),
                    ],
                    axis=1,
                )
            )
        rows = np.concatenate(columns) if columns else np.empty((0, 3), dtype=np.int64)
        self._rows = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]

    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Return every stored row whose hash is in ``hashes``, as the repository does.

        Args:
            hashes: 1-D array of any integer dtype; duplicates are ignored.

        Returns:
            Read-only ``int64`` arrays sorted by ``(hash, song_id, anchor_frame)``.

        Raises:
            TypeError: ``hashes`` is not of an integer dtype.
            ValueError: ``hashes`` is not 1-D.
        """
        array = np.asarray(hashes)
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(MSG_BAD_HASH_DTYPE.format(dtype=array.dtype))
        if array.ndim != 1:
            raise ValueError(MSG_BAD_HASH_SHAPE.format(shape=array.shape))
        query = [int(h) for h in np.unique(array).tolist() if 0 <= h < STORED_HASH_LIMIT]
        selected = self._rows[np.isin(self._rows[:, 0], np.asarray(query, dtype=np.int64))]
        columns = []
        for k in range(selected.shape[1]):
            column = np.ascontiguousarray(selected[:, k], dtype=np.int64)
            column.setflags(write=False)
            columns.append(column)
        return HashHits(hashes=columns[0], song_ids=columns[1], anchor_frames=columns[2])

    def get_songs(self, song_ids: Sequence[int]) -> dict[int, Song]:
        """Return the songs with the given ids; missing ids are absent.

        Args:
            song_ids: Song ids.

        Returns:
            Mapping of id to song.
        """
        return {i: self._songs[i] for i in song_ids if i in self._songs}
