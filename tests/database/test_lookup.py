"""Tests for hash lookup (docs/08 section 9.7, T-DB-10…13; docs/06 section 4)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import AudioConfig, FingerprintConfig, LibraryConfig
from sonic_fingerprint.database.repository import (
    LOOKUP_LINEAR_SQL,
    LOOKUP_SQL,
    FingerprintRepository,
    LinearScanIndex,
)
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.models import AudioData, Fingerprint, HashHits, HashIndex

FP_CONFIG = FingerprintConfig()
LIBRARY = LibraryConfig()
SMALL_SPACE = 2_000  # a small hash space, so songs share hashes and posting lists are long
N_SONGS = 6

FingerprintFactory = Callable[..., Fingerprint]
ShaFactory = Callable[[object], str]
Rows = npt.NDArray[np.int64]


@pytest.fixture
def library(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> Iterator[tuple[FingerprintRepository, Rows]]:
    """A library of songs that share many hashes, and every stored row ``(hash, song, frame)``."""
    rows = []
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo:
        for i in range(N_SONGS):
            fp = make_fingerprint(800, seed=100 + i, hash_space=SMALL_SPACE)
            song = repo.add_song(
                title=f"S{i}",
                artist="A",
                file_path=None,
                duration_s=60.0,
                content_sha256=sha(i),
                fingerprint=fp,
            )
            rows.append(
                np.stack(
                    [
                        fp.hashes.astype(np.int64),
                        np.full(len(fp), song.id, dtype=np.int64),
                        fp.anchor_frames.astype(np.int64),
                    ],
                    axis=1,
                )
            )
        yield repo, np.concatenate(rows)


def _brute_force(stored: Rows, query: npt.ArrayLike) -> Rows:
    """Every stored row whose hash is in ``query``, sorted by (hash, song_id, anchor_frame)."""
    keep = stored[np.isin(stored[:, 0], np.asarray(query))]
    return keep[np.lexsort((keep[:, 2], keep[:, 1], keep[:, 0]))]


def _as_rows(hits: HashHits) -> Rows:
    return np.stack([hits.hashes, hits.song_ids, hits.anchor_frames], axis=1)


def _assert_same(a: HashHits, b: HashHits) -> None:
    for name in ("hashes", "song_ids", "anchor_frames"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


# --------------------------------------------------------------------- T-DB-10
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lookup_equals_brute_force(library: tuple[FingerprintRepository, Rows], seed: int) -> None:
    """T-DB-10: random queries mixing stored and absent hashes, with repeats."""
    repo, stored = library
    rng = np.random.default_rng(seed)
    query = rng.integers(0, 2 * SMALL_SPACE, 300, dtype=np.int64)
    hits = repo.lookup(query)
    np.testing.assert_array_equal(_as_rows(hits), _brute_force(stored, query))


def test_lookup_ignores_duplicate_query_hashes(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    repo, stored = library
    query = stored[:50, 0]
    _assert_same(repo.lookup(np.concatenate([query, query, query[::-1]])), repo.lookup(query))


def test_lookup_of_absent_hashes_is_empty(library: tuple[FingerprintRepository, Rows]) -> None:
    repo, _ = library
    hits = repo.lookup(np.array([SMALL_SPACE + 1, SMALL_SPACE + 2], dtype=np.int64))
    assert hits.hashes.size == hits.song_ids.size == hits.anchor_frames.size == 0


# --------------------------------------------------------------------- T-DB-11
def test_lookup_of_more_than_one_chunk_is_correct_and_sorted(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    """T-DB-11: 1 800 distinct hashes need two statements of at most 900."""
    repo, stored = library
    query = np.arange(0, 2 * SMALL_SPACE, 2, dtype=np.int64)[::-1]  # 2 000 values, descending
    assert np.unique(query).size > 2 * LIBRARY.lookup_chunk_size
    hits = repo.lookup(query)
    np.testing.assert_array_equal(_as_rows(hits), _brute_force(stored, query))
    rows = _as_rows(hits)
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    np.testing.assert_array_equal(order, np.arange(len(rows)))


@pytest.mark.parametrize("chunk", [1, 7, 900])
def test_lookup_does_not_depend_on_the_chunk_size(
    library: tuple[FingerprintRepository, Rows], db_path: Path, chunk: int
) -> None:
    repo, stored = library
    query = stored[::5, 0]
    with FingerprintRepository.open(
        db_path, FP_CONFIG, LibraryConfig(lookup_chunk_size=chunk)
    ) as other:
        _assert_same(other.lookup(query), repo.lookup(query))


# --------------------------------------------------------------------- T-DB-12
def _plan(repo: FingerprintRepository, template: str) -> str:
    sql = "EXPLAIN QUERY PLAN " + template.format(placeholders="?,?,?")
    return " | ".join(str(row[-1]) for row in repo._conn.execute(sql, (1, 2, 3)))


def test_lookup_uses_the_covering_index(library: tuple[FingerprintRepository, Rows]) -> None:
    """T-DB-12: the exact statement ``lookup`` runs is answered from the covering index."""
    repo, _ = library
    plan = _plan(repo, LOOKUP_SQL)
    assert "USING COVERING INDEX idx_fingerprints_hash_cover" in plan, plan


def test_linear_lookup_scans_the_table(library: tuple[FingerprintRepository, Rows]) -> None:
    repo, _ = library
    plan = _plan(repo, LOOKUP_LINEAR_SQL)
    assert "SCAN fingerprints" in plan, plan
    assert "INDEX" not in plan, plan


# --------------------------------------------------------------------- T-DB-13
@pytest.mark.parametrize("seed", [3, 4])
def test_indexed_and_linear_lookup_return_identical_arrays(
    library: tuple[FingerprintRepository, Rows], seed: int
) -> None:
    """T-DB-13."""
    repo, _ = library
    query = np.random.default_rng(seed).integers(0, SMALL_SPACE, 1_500, dtype=np.int64)
    _assert_same(repo.lookup(query), repo.lookup_linear(query))


def test_linear_scan_index_wraps_lookup_linear(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    repo, stored = library
    index: HashIndex = LinearScanIndex(repo)
    _assert_same(index.lookup(stored[:200, 0]), repo.lookup(stored[:200, 0]))


def test_repository_is_a_hash_index(library: tuple[FingerprintRepository, Rows]) -> None:
    repo, stored = library
    index: HashIndex = repo
    assert index.lookup(stored[:1, 0]).hashes.size >= 1


# --------------------------------------------------------------------- input handling
@pytest.mark.parametrize("dtype", [np.uint32, np.int32, np.int64, np.uint64, np.uint16])
def test_lookup_accepts_any_integer_dtype(
    library: tuple[FingerprintRepository, Rows], dtype: type[np.integer]
) -> None:
    """The matcher passes the fingerprint's ``uint32`` hashes directly."""
    repo, stored = library
    query = stored[:100, 0]
    _assert_same(repo.lookup(query.astype(dtype)), repo.lookup(query))


def test_lookup_drops_values_no_stored_hash_can_have(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    repo, stored = library
    query = stored[:20, 0]
    extremes = np.array([-1, -(2**40), 2**31, 2**62], dtype=np.int64)
    _assert_same(repo.lookup(np.concatenate([query, extremes])), repo.lookup(query))
    huge = np.array([2**64 - 1, int(query[0])], dtype=np.uint64)
    _assert_same(repo.lookup(huge), repo.lookup(query[:1]))


@pytest.mark.parametrize(
    "bad", [np.array([1.0, 2.0]), np.array([True, False]), np.array(["1", "2"])]
)
def test_lookup_rejects_non_integer_arrays(
    library: tuple[FingerprintRepository, Rows], bad: npt.NDArray[np.generic]
) -> None:
    repo, _ = library
    with pytest.raises(TypeError, match="integer array"):
        repo.lookup(bad)  # type: ignore[arg-type]


def test_lookup_rejects_two_dimensional_arrays(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    repo, _ = library
    with pytest.raises(ValueError, match="1-D"):
        repo.lookup(np.zeros((2, 2), dtype=np.int64))


@pytest.mark.parametrize("query", [np.array([], dtype=np.int64), np.array([5, 6], dtype=np.int64)])
def test_lookup_returns_read_only_contiguous_int64(
    library: tuple[FingerprintRepository, Rows], query: Rows
) -> None:
    repo, stored = library
    for hits in (repo.lookup(query), repo.lookup(stored[:10, 0])):
        for array in (hits.hashes, hits.song_ids, hits.anchor_frames):
            assert array.dtype == np.int64
            assert array.ndim == 1
            assert array.flags.c_contiguous
            assert not array.flags.writeable


def test_lookup_does_not_change_its_argument(
    library: tuple[FingerprintRepository, Rows],
) -> None:
    repo, stored = library
    query = stored[:50, 0][::-1].copy()
    before = query.copy()
    repo.lookup(query)
    np.testing.assert_array_equal(query, before)


# --------------------------------------------------------------------- real fingerprints
@pytest.mark.integration
def test_every_landmark_of_a_registered_song_is_found(
    db_path: Path, audio_data: Callable[..., AudioData]
) -> None:
    """A song generated, fingerprinted, and stored finds all of its own landmarks."""
    generator = FingerprintGenerator(FP_CONFIG, AudioConfig())
    samples = make_song(seed=7, duration_s=20.0, sample_rate=FP_CONFIG.sample_rate)
    audio = audio_data(samples, FP_CONFIG.sample_rate, source_name="song7")
    fp = generator.generate(audio)
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo:
        song = repo.add_song(
            title="Synthetic 7",
            artist="",
            file_path=None,
            duration_s=audio.metadata.duration_s,
            content_sha256=audio.metadata.content_sha256,
            fingerprint=fp,
        )
        hits = repo.lookup(fp.hashes)
    stored = {(int(h), int(f)) for h, f in zip(fp.hashes, fp.anchor_frames, strict=True)}
    found = set(zip(hits.hashes.tolist(), hits.anchor_frames.tolist(), strict=True))
    assert np.all(hits.song_ids == song.id)
    assert found == stored
