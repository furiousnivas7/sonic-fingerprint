"""Tests for ``matching.matcher`` (docs/08 section 9.8, T-MT-01…06, 08, 12…16; docs/07 section 8).

Songs come from ``make_song``. Results on synthetic audio check correctness; they are not
evidence about real music. T-MT-07 and T-MT-09…11 belong to Phase 09.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import AudioConfig, FingerprintConfig, LibraryConfig, MatchingConfig
from sonic_fingerprint.database.repository import FingerprintRepository
from sonic_fingerprint.errors import ConfigMismatchError
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.matching.matcher import (
    REASON_AMBIGUOUS,
    REASON_BELOW_MIN_VOTES,
    REASON_INSUFFICIENT_LANDMARKS,
    REASON_NO_HASH_HITS,
    REASON_STRONG,
    REASON_WEAK,
    InMemoryIndex,
    Pairs,
    SongMatcher,
    SongVote,
    confidence_score,
    decide,
    pair_hits,
    vote,
    vote_by_song,
)
from sonic_fingerprint.models import (
    AudioData,
    AudioMetadata,
    Fingerprint,
    HashHits,
    MatchStatus,
    RecognitionResult,
    Song,
)

FP = FingerprintConfig()
AC = AudioConfig()
MC = MatchingConfig()
FS, H = FP.sample_rate, FP.hop_length
GENERATOR = FingerprintGenerator(FP, AC)

N_SONGS = 6
SONG_S = 20.0
EXCERPT_S = 5.0
FIRST_ID = 11  # ids that are not 1..n, so a test cannot pass by confusing index and id


# ------------------------------------------------------------------------ helpers
def _audio(samples: npt.NDArray[np.float32]) -> AudioData:
    data = np.ascontiguousarray(samples, dtype=np.float32)[:, np.newaxis]
    data.flags.writeable = False
    n = data.shape[0]
    metadata = AudioMetadata(
        format="WAV",
        subtype="FLOAT",
        sample_rate=FS,
        n_channels=1,
        n_samples=n,
        duration_s=n / FS,
        file_size_bytes=data.nbytes,
        content_sha256="0" * 64,
        source_name="<memory>",
    )
    return AudioData(samples=data, sample_rate=FS, metadata=metadata)


def _song(song_id: int, n_fingerprints: int = 0, duration_s: float = SONG_S) -> Song:
    return Song(
        id=song_id,
        title=f"song {song_id}",
        artist="artist",
        file_path=None,
        duration_s=duration_s,
        content_sha256=f"{song_id:064x}",
        n_fingerprints=n_fingerprints,
        created_at="2026-01-01T00:00:00Z",
    )


def _fp(hashes: list[int], frames: list[int], config_id: str = FP.config_id) -> Fingerprint:
    return Fingerprint(
        hashes=np.asarray(hashes, dtype=np.uint32),
        anchor_frames=np.asarray(frames, dtype=np.int32),
        n_peaks=max(1, len(hashes)),
        duration_s=1.0,
        config_id=config_id,
    )


def _hits(rows: list[tuple[int, int, int]]) -> HashHits:
    array = np.asarray(sorted(rows), dtype=np.int64).reshape(-1, 3)
    return HashHits(hashes=array[:, 0], song_ids=array[:, 1], anchor_frames=array[:, 2])


def _matcher(index: InMemoryIndex, config: MatchingConfig = MC) -> SongMatcher:
    return SongMatcher(index, index, config, FP)


def _without_timings(result: RecognitionResult) -> RecognitionResult:
    return dataclasses.replace(
        result, diagnostics=dataclasses.replace(result.diagnostics, timings_ms={})
    )


@dataclasses.dataclass(frozen=True)
class Library:
    """Reference audio, songs and fingerprints for the matcher tests."""

    audio: dict[int, npt.NDArray[np.float32]]
    entries: list[tuple[Song, Fingerprint]]

    @property
    def index(self) -> InMemoryIndex:
        return InMemoryIndex(self.entries)


@pytest.fixture(scope="module")
def library() -> Library:
    """Six 20 s synthetic songs with ids 11..16."""
    audio, entries = {}, []
    for k in range(N_SONGS):
        song_id = FIRST_ID + k
        samples = make_song(300 + k, SONG_S, FS)
        fingerprint = GENERATOR.generate(_audio(samples))
        audio[song_id] = samples
        entries.append((_song(song_id, len(fingerprint)), fingerprint))
    return Library(audio, entries)


def _excerpt(library: Library, song_id: int, start: int) -> Fingerprint:
    samples = library.audio[song_id][start : start + round(EXCERPT_S * FS)]
    return GENERATOR.generate(_audio(samples))


# ------------------------------------------------------------------------ T-MT-01, 02
def test_t_mt_01_hand_computed_vote() -> None:
    offsets = np.asarray([9, 5, 10, 5, 6, 9, 9], dtype=np.int64)
    query = np.asarray([0, 1, 2, 3, 4, 5, 5], dtype=np.int64)
    # w = 1: window [d, d + 2]. Starts 5 -> {5, 5, 6} = 3; 9 -> {9, 9, 9, 10} = 4.
    assert vote(offsets, query, 1) == (4, 9, 3)  # query landmarks {0, 2, 5}


def test_t_mt_01_pairing_and_ranking_by_hand() -> None:
    query = _fp([10, 20, 30], [0, 1, 2])
    hits = _hits([(10, 1, 100), (20, 1, 101), (30, 1, 102), (10, 2, 50), (99, 3, 7)])
    pairs = pair_hits(query, hits)
    got = sorted(
        zip(
            pairs.query_index.tolist(), pairs.song_ids.tolist(), pairs.offsets.tolist(), strict=True
        )
    )
    assert got == [(0, 1, 100), (0, 2, 50), (1, 1, 100), (2, 1, 100)]
    assert vote_by_song(pairs, 1) == [SongVote(1, 3, 100, 3), SongVote(2, 1, 50, 1)]


def test_pair_hits_repeats_a_hash_once_per_stored_row_and_query_landmark() -> None:
    query = _fp([10, 10], [0, 4])  # one hash at two query frames
    hits = _hits([(10, 1, 20), (10, 1, 24), (10, 2, 3)])
    pairs = pair_hits(query, hits)
    assert pairs.offsets.size == 6
    assert sorted(pairs.offsets.tolist()) == sorted([20, 24, 3, 16, 20, -1])
    assert all(a.dtype == np.int64 for a in (pairs.song_ids, pairs.offsets, pairs.query_index))


def test_pair_hits_with_no_hits_is_empty() -> None:
    pairs = pair_hits(_fp([10], [0]), _hits([]))
    assert pairs.offsets.size == 0
    assert vote_by_song(pairs, 1) == []


@pytest.mark.parametrize(
    ("w", "offsets", "expected_votes"),
    [
        (0, [0, 1], 1),  # W = 1: only equal offsets share a window
        (0, [4, 4], 2),
        (1, [0, 2], 2),  # d + 2w is inside
        (1, [0, 3], 1),  # d + 2w + 1 is outside
        (2, [0, 4], 2),
        (2, [0, 5], 1),
    ],
)
def test_t_mt_02_window_semantics(w: int, offsets: list[int], expected_votes: int) -> None:
    array = np.asarray(offsets, dtype=np.int64)
    votes, _, _ = vote(array, np.arange(array.size, dtype=np.int64), w)
    assert votes == expected_votes


def test_window_tie_goes_to_the_smallest_start_and_mode_tie_to_the_smallest_offset() -> None:
    offsets = np.asarray([20, 21, 3, 4], dtype=np.int64)
    assert vote(offsets, np.arange(4, dtype=np.int64), 1) == (2, 3, 2)
    offsets = np.asarray([7, 8, 8, 7], dtype=np.int64)  # mode tie between 7 and 8
    assert vote(offsets, np.arange(4, dtype=np.int64), 1)[1] == 7


def test_unique_landmarks_counts_query_landmarks_not_pairs() -> None:
    offsets = np.asarray([5, 5, 5], dtype=np.int64)
    assert vote(offsets, np.asarray([2, 2, 2], dtype=np.int64), 1) == (3, 5, 1)


# ------------------------------------------------------------------------ T-MT-03, 04
@pytest.mark.parametrize("song_id", [FIRST_ID, FIRST_ID + 3, FIRST_ID + N_SONGS - 1])
def test_t_mt_03_exact_excerpt_finds_song_and_offset(library: Library, song_id: int) -> None:
    start_frame = 160
    result = _matcher(library.index).identify(_excerpt(library, song_id, start_frame * H))
    assert result.status is MatchStatus.STRONG_MATCH
    assert result.best is not None
    assert result.best.song_id == song_id
    assert abs(result.best.offset_frames - start_frame) <= 1
    assert result.best.offset_seconds == pytest.approx(result.best.offset_frames * H / FS)


@pytest.mark.parametrize("start", [1, 97, 12_345, 4 * FS + 129])
def test_t_mt_04_excerpt_at_arbitrary_sample(library: Library, start: int) -> None:
    song_id = FIRST_ID + 2
    result = _matcher(library.index).identify(_excerpt(library, song_id, start))
    assert result.best is not None
    assert result.best.song_id == song_id
    assert abs(result.best.offset_frames - start / H) <= 1


# ------------------------------------------------------------------------ T-MT-05, 06
def test_t_mt_05_empty_library_gives_no_hash_hits(library: Library) -> None:
    result = _matcher(InMemoryIndex([])).identify(_excerpt(library, FIRST_ID, 0))
    assert result.status is MatchStatus.NO_MATCH
    assert result.diagnostics.reason == REASON_NO_HASH_HITS
    assert result.best is None
    assert result.candidates == ()
    assert result.diagnostics.n_hash_hits == 0


def test_t_mt_06_empty_fingerprint_gives_insufficient_landmarks(library: Library) -> None:
    result = _matcher(library.index).identify(_fp([], []))
    assert result.status is MatchStatus.NO_MATCH
    assert result.diagnostics.reason == REASON_INSUFFICIENT_LANDMARKS
    assert result.best is None
    assert result.candidates == ()
    assert set(result.diagnostics.timings_ms) == {"lookup", "voting"}


# ------------------------------------------------------------------------ T-MT-08
def test_t_mt_08_ties_are_ranked_by_song_id(library: Library) -> None:
    _, fingerprint = library.entries[0]
    twins = InMemoryIndex([(_song(42), fingerprint), (_song(7), fingerprint)])
    result = _matcher(twins).identify(_excerpt(library, FIRST_ID, 50 * H))
    assert [c.song_id for c in result.candidates] == [7, 42]
    assert result.candidates[0].votes == result.candidates[1].votes
    assert result.status is MatchStatus.NO_MATCH
    assert result.diagnostics.reason == REASON_AMBIGUOUS


def test_t_mt_08_ranking_is_deterministic(library: Library) -> None:
    query = _excerpt(library, FIRST_ID + 1, 3 * FS)
    first = _matcher(library.index).identify(query)
    again = _matcher(InMemoryIndex(list(reversed(library.entries)))).identify(query)
    assert _without_timings(first) == _without_timings(again)
    votes = [(-c.votes, c.song_id) for c in first.candidates]
    assert votes == sorted(votes)


# ------------------------------------------------------------------------ T-MT-12
@pytest.fixture(scope="module")
def stored(
    library: Library, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[FingerprintRepository, InMemoryIndex]]:
    """The same songs in a file-backed repository and in memory, with the repository's ids."""
    path: Path = tmp_path_factory.mktemp("matcher") / "library.sqlite3"
    repository = FingerprintRepository.open(path, FP, LibraryConfig())
    entries = []
    for song, fingerprint in library.entries:
        added = repository.add_song(
            title=song.title,
            artist=song.artist,
            file_path=None,
            duration_s=song.duration_s,
            content_sha256=song.content_sha256,
            fingerprint=fingerprint,
        )
        entries.append((added, fingerprint))
    yield repository, InMemoryIndex(entries)
    repository.close()


def test_t_mt_12_in_memory_index_matches_the_repository(
    library: Library, stored: tuple[FingerprintRepository, InMemoryIndex]
) -> None:
    repository, memory = stored
    all_hashes = np.unique(np.concatenate([fp.hashes for _, fp in library.entries]))
    probe = np.concatenate([all_hashes.astype(np.int64), [-1, 1 << 31, 12_345]])
    from_db, from_memory = repository.lookup(probe), memory.lookup(probe)
    for name in ("hashes", "song_ids", "anchor_frames"):
        assert np.array_equal(getattr(from_db, name), getattr(from_memory, name))
        assert getattr(from_memory, name).dtype == np.int64
    for song_id, start in [(FIRST_ID, 0), (FIRST_ID + 4, 7 * FS + 5)]:
        query = _excerpt(library, song_id, start)
        via_db = SongMatcher(repository, repository, MC, FP).identify(query)
        via_memory = _matcher(memory).identify(query)
        assert _without_timings(via_db) == _without_timings(via_memory)


# ------------------------------------------------------------------------ T-MT-13
def test_t_mt_13_result_does_not_depend_on_landmark_order(library: Library) -> None:
    query = _excerpt(library, FIRST_ID + 5, 2 * FS)
    order = np.random.default_rng(0).permutation(len(query))
    shuffled = dataclasses.replace(
        query, hashes=query.hashes[order], anchor_frames=query.anchor_frames[order]
    )
    matcher = _matcher(library.index)
    assert _without_timings(matcher.identify(query)) == _without_timings(matcher.identify(shuffled))


# ------------------------------------------------------------------------ T-MT-14
def test_t_mt_14_diagnostics_are_populated(library: Library) -> None:
    query = _excerpt(library, FIRST_ID + 2, FS)
    result = _matcher(library.index).identify(query)
    d = result.diagnostics
    assert d.n_query_landmarks == len(query)
    assert d.n_unique_query_hashes == np.unique(query.hashes).size
    assert d.n_hash_hits >= d.best_votes > 0
    assert d.n_candidate_songs >= len(result.candidates)
    assert result.best is not None
    assert d.best_votes == result.best.votes
    assert d.runner_up_votes == result.candidates[1].votes
    assert d.vote_ratio == pytest.approx(d.best_votes / max(d.runner_up_votes, 1))
    assert d.reason == REASON_STRONG
    assert set(d.timings_ms) == {"lookup", "voting"}
    assert all(t >= 0.0 for t in d.timings_ms.values())
    assert result.query_duration_s == query.duration_s
    assert result.config_id == FP.config_id


# ------------------------------------------------------------------------ T-MT-15
def test_t_mt_15_different_config_id_raises(library: Library) -> None:
    other = FingerprintConfig(fan_out=FP.fan_out + 1)
    query = dataclasses.replace(_excerpt(library, FIRST_ID, 0), config_id=other.config_id)
    with pytest.raises(ConfigMismatchError) as info:
        _matcher(library.index).identify(query)
    assert info.value.db_config_id == other.config_id
    assert info.value.active_config_id == FP.config_id
    assert other.config_id in str(info.value)
    assert FP.config_id in str(info.value)


# ------------------------------------------------------------------------ T-MT-16
@pytest.mark.parametrize("top_k", [1, 2, 3])
def test_t_mt_16_top_k_is_respected(library: Library, top_k: int) -> None:
    config = dataclasses.replace(MC, top_k=top_k)
    result = _matcher(library.index, config).identify(_excerpt(library, FIRST_ID, 0))
    assert len(result.candidates) == min(top_k, result.diagnostics.n_candidate_songs)
    assert result.diagnostics.n_candidate_songs > 1


def test_t_mt_16_best_is_none_exactly_when_no_match(library: Library) -> None:
    matcher = _matcher(library.index)
    noise = np.random.default_rng(1).standard_normal(round(EXCERPT_S * FS)).astype(np.float32)
    queries = [
        _excerpt(library, FIRST_ID, 0),
        _fp([], []),
        GENERATOR.generate(_audio(0.5 * noise)),
        GENERATOR.generate(_audio(make_song(9_999, EXCERPT_S, FS))),
    ]
    statuses = set()
    for query in queries:
        result = matcher.identify(query)
        statuses.add(result.status)
        assert (result.best is None) == (result.status is MatchStatus.NO_MATCH)
        if result.best is not None:
            assert result.best == result.candidates[0]
    assert MatchStatus.NO_MATCH in statuses
    assert MatchStatus.STRONG_MATCH in statuses


# ------------------------------------------------------------------------ decision and score
def _votes(*values: int) -> list[SongVote]:
    return [SongVote(i + 1, v, 0, v) for i, v in enumerate(values)]


@pytest.mark.parametrize(
    ("n_landmarks", "ranked", "expected"),
    [
        (0, _votes(100), (MatchStatus.NO_MATCH, REASON_INSUFFICIENT_LANDMARKS)),
        (10, [], (MatchStatus.NO_MATCH, REASON_NO_HASH_HITS)),
        (10, _votes(5), (MatchStatus.NO_MATCH, REASON_BELOW_MIN_VOTES)),
        (10, _votes(60, 40), (MatchStatus.NO_MATCH, REASON_AMBIGUOUS)),
        (10, _votes(60, 10), (MatchStatus.STRONG_MATCH, REASON_STRONG)),
        (10, _votes(30), (MatchStatus.WEAK_MATCH, REASON_WEAK)),
    ],
)
def test_decide_applies_the_rules_in_order(
    n_landmarks: int, ranked: list[SongVote], expected: tuple[MatchStatus, str]
) -> None:
    assert decide(n_landmarks, ranked, MC) == expected


def test_confidence_score_examples() -> None:
    assert confidence_score(0, 0, 50) == 0.0
    assert confidence_score(100, 0, 50) == 1.0
    assert confidence_score(25, 0, 50) == pytest.approx(0.5)
    assert confidence_score(100, 25, 50) == pytest.approx(0.75)


def test_only_the_best_candidate_of_an_accepted_result_has_a_score(library: Library) -> None:
    result = _matcher(library.index).identify(_excerpt(library, FIRST_ID, 0))
    assert result.best is not None
    assert 0.0 < result.best.confidence_score <= 1.0
    d = result.diagnostics
    assert result.best.confidence_score == pytest.approx(
        confidence_score(d.best_votes, d.runner_up_votes, MC.strong_votes)
    )
    assert all(c.confidence_score == 0.0 for c in result.candidates[1:])


def test_no_match_candidates_all_score_zero(library: Library) -> None:
    _, fingerprint = library.entries[0]
    twins = InMemoryIndex([(_song(1), fingerprint), (_song(2), fingerprint)])
    result = _matcher(twins).identify(_excerpt(library, FIRST_ID, 0))
    assert result.status is MatchStatus.NO_MATCH
    assert [c.confidence_score for c in result.candidates] == [0.0, 0.0]


# ------------------------------------------------------------------------ catalogue gaps
class _ForgetfulCatalog:
    """A catalogue that has lost one song, as after a concurrent ``remove_song``."""

    def __init__(self, index: InMemoryIndex, lost: int) -> None:
        self._index, self._lost = index, lost

    def get_songs(self, song_ids: list[int]) -> dict[int, Song]:
        return {k: v for k, v in self._index.get_songs(song_ids).items() if k != self._lost}


def test_songs_missing_from_the_catalogue_are_dropped_before_the_decision(
    library: Library, caplog: pytest.LogCaptureFixture
) -> None:
    index = library.index
    lost = FIRST_ID + 1
    matcher = SongMatcher(index, _ForgetfulCatalog(index, lost), MC, FP)
    result = matcher.identify(_excerpt(library, lost, 0))
    assert lost not in [c.song_id for c in result.candidates]
    assert result.status is MatchStatus.NO_MATCH
    assert result.best is None
    assert str(lost) in caplog.text


# ------------------------------------------------------------------------ InMemoryIndex
def test_in_memory_index_rejects_duplicate_song_ids() -> None:
    fingerprint = _fp([1], [0])
    with pytest.raises(ValueError, match="song id 3"):
        InMemoryIndex([(_song(3), fingerprint), (_song(3), fingerprint)])


def test_in_memory_index_lookup_validates_and_returns_read_only_rows() -> None:
    index = InMemoryIndex([(_song(1), _fp([5, 9], [0, 1])), (_song(2), _fp([5], [3]))])
    with pytest.raises(TypeError):
        index.lookup(np.asarray([5.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1-D"):
        index.lookup(np.asarray([[5]], dtype=np.int64))
    hits = index.lookup(np.asarray([5, 5, -3, 1 << 31], dtype=np.int64))
    assert hits.hashes.tolist() == [5, 5]
    assert hits.song_ids.tolist() == [1, 2]
    assert hits.anchor_frames.tolist() == [0, 3]
    assert not hits.hashes.flags.writeable
    assert index.lookup(np.asarray([], dtype=np.uint32)).hashes.size == 0
    assert index.get_songs([2, 99]) == {2: _song(2)}


def test_pairs_and_votes_are_frozen() -> None:
    pairs = Pairs(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
    with pytest.raises(dataclasses.FrozenInstanceError):
        pairs.offsets = np.zeros(1, np.int64)  # type: ignore[misc]
