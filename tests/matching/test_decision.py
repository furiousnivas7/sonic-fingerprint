"""Decision rule and confidence score (docs/05 section 10; docs/08 section 9.8: T-MT-07, 09…11).

Boundary tests build fingerprints by hand so that every vote count is exact. The unknown
and near-duplicate tests use ``make_song``; synthetic results are not evidence about real
music. The confidence score is a heuristic, **not a probability**.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import AudioConfig, FingerprintConfig, MatchingConfig
from sonic_fingerprint.evaluation.augment import add_noise, apply_gain
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.matching.matcher import (
    REASON_AMBIGUOUS,
    REASON_BELOW_MIN_VOTES,
    REASON_NO_HASH_HITS,
    REASON_STRONG,
    REASON_WEAK,
    InMemoryIndex,
    SongMatcher,
    confidence_score,
)
from sonic_fingerprint.models import (
    AudioData,
    AudioMetadata,
    Fingerprint,
    MatchStatus,
    RecognitionResult,
    Song,
)

FP = FingerprintConfig()
MC = MatchingConfig()
FS = FP.sample_rate
GENERATOR = FingerprintGenerator(FP, AudioConfig())
QUERY_HASH_BASE = 1_000  # hand-built hashes: QUERY_HASH_BASE + k, all distinct
BEST_OFFSET, RUNNER_UP_OFFSET = 500, 300  # frames; far apart, so the votes never mix
N_LIBRARY, SONG_S, CLIP_S = 10, 30.0, 5.0


def _song(song_id: int) -> Song:
    return Song(song_id, f"song {song_id}", "", None, SONG_S, f"{song_id:064x}", 0, "")


def _fp(hashes: npt.NDArray[np.int64], frames: npt.NDArray[np.int64]) -> Fingerprint:
    order = np.lexsort((hashes, frames))
    return Fingerprint(
        hashes=hashes[order].astype(np.uint32),
        anchor_frames=frames[order].astype(np.int32),
        n_peaks=max(1, hashes.size),
        duration_s=CLIP_S,
        config_id=FP.config_id,
    )


def _votes_case(best: int, runner_up: int, config: MatchingConfig = MC) -> RecognitionResult:
    """A query of ``max(best, runner_up)`` landmarks; song 1 matches ``best`` of them at one
    offset and song 2 matches ``runner_up`` of them at another."""
    n = max(best, runner_up, 1)
    hashes = QUERY_HASH_BASE + np.arange(n, dtype=np.int64)
    frames = np.arange(n, dtype=np.int64)
    entries = [
        (_song(1), _fp(hashes[:best], frames[:best] + BEST_OFFSET)),
        (_song(2), _fp(hashes[:runner_up], frames[:runner_up] + RUNNER_UP_OFFSET)),
    ]
    index = InMemoryIndex([(s, f) for s, f in entries if len(f)])
    return SongMatcher(index, index, config, FP).identify(_fp(hashes, frames))


def _audio(x: npt.NDArray[np.float32]) -> AudioData:
    samples = np.ascontiguousarray(x, dtype=np.float32)[:, np.newaxis]
    samples.flags.writeable = False
    n = samples.shape[0]
    metadata = AudioMetadata("WAV", "FLOAT", FS, 1, n, n / FS, samples.nbytes, "0" * 64, "q")
    return AudioData(samples=samples, sample_rate=FS, metadata=metadata)


# ------------------------------------------------------------------------ T-MT-10 boundaries
@pytest.mark.parametrize(
    ("best", "runner_up", "status", "reason"),
    [
        (MC.min_votes - 1, 0, MatchStatus.NO_MATCH, REASON_BELOW_MIN_VOTES),
        (MC.min_votes, 0, MatchStatus.WEAK_MATCH, REASON_WEAK),
        (MC.strong_votes - 1, 0, MatchStatus.WEAK_MATCH, REASON_WEAK),
        (MC.strong_votes, 0, MatchStatus.STRONG_MATCH, REASON_STRONG),
        # min_ratio = 2.0: exactly twice the runner-up is accepted, anything less is not
        (40, 20, MatchStatus.WEAK_MATCH, REASON_WEAK),
        (40, 21, MatchStatus.NO_MATCH, REASON_AMBIGUOUS),
        (60, 30, MatchStatus.STRONG_MATCH, REASON_STRONG),
        (60, 31, MatchStatus.NO_MATCH, REASON_AMBIGUOUS),
        # below min_votes wins over a good ratio; ambiguity wins over "strong"
        (MC.min_votes - 1, 1, MatchStatus.NO_MATCH, REASON_BELOW_MIN_VOTES),
        (100, 100, MatchStatus.NO_MATCH, REASON_AMBIGUOUS),
    ],
)
def test_t_mt_10_status_boundaries(
    best: int, runner_up: int, status: MatchStatus, reason: str
) -> None:
    result = _votes_case(best, runner_up)
    assert (result.diagnostics.best_votes, result.diagnostics.runner_up_votes) == (
        best,
        runner_up,
    )
    assert (result.status, result.diagnostics.reason) == (status, reason)
    assert (result.best is None) == (status is MatchStatus.NO_MATCH)


def test_t_mt_10_boundaries_follow_the_configuration() -> None:
    config = dataclasses.replace(MC, min_votes=5, strong_votes=8, min_ratio=3.0)
    assert _votes_case(4, 0, config).status is MatchStatus.NO_MATCH
    assert _votes_case(5, 0, config).status is MatchStatus.WEAK_MATCH
    assert _votes_case(8, 0, config).status is MatchStatus.STRONG_MATCH
    assert _votes_case(9, 3, config).status is MatchStatus.STRONG_MATCH
    assert _votes_case(9, 4, config).diagnostics.reason == REASON_AMBIGUOUS


def test_no_stored_hash_in_common_is_no_hash_hits() -> None:
    index = InMemoryIndex([(_song(1), _fp(np.array([7]), np.array([0])))])
    query = _fp(QUERY_HASH_BASE + np.arange(30), np.arange(30))
    result = SongMatcher(index, index, MC, FP).identify(query)
    assert (result.status, result.diagnostics.reason) == (MatchStatus.NO_MATCH, REASON_NO_HASH_HITS)


# ------------------------------------------------------------------------ T-MT-11 score
@pytest.mark.parametrize(
    ("best", "runner_up", "expected"),
    [
        (50, 0, 1.0),
        (100, 0, 1.0),
        (25, 0, 0.5),
        (100, 25, 0.75),
        (40, 20, 0.5 * 40 / 50),
        (20, 10, 0.5 * 20 / 50),
        (10, 10, 0.0),
        (0, 0, 0.0),
    ],
)
def test_t_mt_11_formula(best: int, runner_up: int, expected: float) -> None:
    assert confidence_score(best, runner_up, MC.strong_votes) == pytest.approx(expected)


def test_t_mt_11_range_and_monotonicity() -> None:
    previous_row = None
    for v1 in range(1, 121):
        row = [confidence_score(v1, v2, MC.strong_votes) for v2 in range(v1 + 1)]
        assert all(0.0 <= s <= 1.0 for s in row)
        assert all(a >= b for a, b in itertools.pairwise(row))  # falls with v2
        if previous_row is not None:  # rises (or stays) with v1 at every fixed v2
            assert all(b >= a for a, b in zip(previous_row, row, strict=False))
        previous_row = row


@pytest.mark.parametrize(("best", "runner_up"), [(19, 0), (40, 21), (100, 100), (0, 0)])
def test_t_mt_11_no_match_scores_zero(best: int, runner_up: int) -> None:
    result = _votes_case(best, runner_up)
    assert result.status is MatchStatus.NO_MATCH
    assert all(c.confidence_score == 0.0 for c in result.candidates)


@pytest.mark.parametrize(("best", "runner_up"), [(20, 0), (40, 20), (60, 30), (120, 7)])
def test_t_mt_11_accepted_best_carries_the_formula(best: int, runner_up: int) -> None:
    result = _votes_case(best, runner_up)
    assert result.best is not None
    assert result.best.confidence_score == pytest.approx(
        confidence_score(best, runner_up, MC.strong_votes)
    )
    assert all(c.confidence_score == 0.0 for c in result.candidates[1:])


# ------------------------------------------------------------------------ synthetic library
@pytest.fixture(scope="module")
def library() -> tuple[dict[int, npt.NDArray[np.float32]], InMemoryIndex]:
    songs = {k + 1: make_song(4000 + k, SONG_S, FS) for k in range(N_LIBRARY)}
    entries = [(_song(i), GENERATOR.generate(_audio(x))) for i, x in songs.items()]
    return songs, InMemoryIndex(entries)


@pytest.mark.parametrize("seed", range(9500, 9520))
def test_t_mt_07_unknown_synthetic_song_is_no_match(
    library: tuple[dict[int, npt.NDArray[np.float32]], InMemoryIndex], seed: int
) -> None:
    _, index = library
    query = GENERATOR.generate(_audio(make_song(seed, CLIP_S, FS)))
    result = SongMatcher(index, index, MC, FP).identify(query)
    assert result.status is MatchStatus.NO_MATCH
    assert result.best is None
    assert result.diagnostics.best_votes < MC.min_votes


@pytest.mark.parametrize("variant", ["gain", "noise"])
def test_t_mt_09_near_identical_songs_are_ambiguous(
    library: tuple[dict[int, npt.NDArray[np.float32]], InMemoryIndex], variant: str
) -> None:
    songs, _ = library
    original = songs[1]
    if variant == "gain":  # different bytes, identical fingerprint (gain invariance)
        twin = apply_gain(original, -0.1)
    else:  # a slightly different recording of the same song
        twin = add_noise(original, 40.0, "white", np.random.default_rng(0))
    entries = [
        (_song(1), GENERATOR.generate(_audio(original))),
        (_song(2), GENERATOR.generate(_audio(twin))),
    ]
    index = InMemoryIndex(entries)
    start = 7 * FS + 123
    query = GENERATOR.generate(_audio(original[start : start + round(CLIP_S * FS)]))
    result = SongMatcher(index, index, MC, FP).identify(query)
    assert (result.status, result.diagnostics.reason) == (MatchStatus.NO_MATCH, REASON_AMBIGUOUS)
    assert {c.song_id for c in result.candidates} == {1, 2}
    assert result.diagnostics.best_votes >= MC.strong_votes  # strong evidence, but for two songs
