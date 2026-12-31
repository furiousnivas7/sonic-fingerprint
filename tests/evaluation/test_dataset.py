"""Tests for ``evaluation.dataset`` (docs/08 sections 6.2-6.5; T-EV-07, T-EV-08, T-EV-09)."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from sonic_fingerprint.evaluation import dataset
from sonic_fingerprint.evaluation.dataset import (
    MANIFEST_COLUMNS,
    MAX_REDRAWS,
    SKIP_SILENT,
    SKIP_TOO_SHORT,
    SPLIT_SEED,
    Track,
    file_sha256,
    load_manifest,
    make_queries,
    queries_digest,
    split_tracks,
    verify_files,
    write_manifest,
)

FS = 11025
LENGTHS = (10.0, 5.0, 3.0, 2.0)


def _sha(n: int) -> str:
    return hashlib.sha256(str(n).encode()).hexdigest()


def _track(n: int, **changes: object) -> Track:
    track = Track(
        track_id=f"t{n:03d}",
        source="synthetic",
        source_url=f"https://example.invalid/{n}",
        title=f"Song {n}",
        artist="",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        duration_s=30.0,
        sha256=_sha(n),
        pool="dev",
        role="library",
        file=f"audio/t{n:03d}.wav",
        genre="rock",
    )
    return dataclasses.replace(track, **changes)  # type: ignore[arg-type]


def _write_rows(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(n: int, **changes: str) -> dict[str, str]:
    row = {k: str(v) for k, v in dataclasses.asdict(_track(n)).items()}
    row.update(changes)
    return row


# ------------------------------------------------------------------------ manifest
def test_manifest_round_trip(tmp_path: Path) -> None:
    tracks = [_track(2, pool="test", role="unknown"), _track(1, artist="A", genre="")]
    path = tmp_path / "tracks.csv"
    write_manifest(path, tracks)
    loaded = load_manifest(path)
    assert loaded == tuple(sorted(tracks, key=lambda t: t.track_id))
    assert path.read_text().splitlines()[0] == ",".join(MANIFEST_COLUMNS)


def test_manifest_columns_may_come_in_any_order(tmp_path: Path) -> None:
    path = _write_rows(tmp_path / "m.csv", [_row(1)], tuple(reversed(MANIFEST_COLUMNS)))
    assert load_manifest(path) == (_track(1),)


@pytest.mark.parametrize("column", ["license", "license_url", "title", "sha256", "file", "pool"])
def test_t_ev_09_rejects_an_empty_required_field(tmp_path: Path, column: str) -> None:
    path = _write_rows(tmp_path / "m.csv", [_row(1), _row(2, **{column: "  "})], MANIFEST_COLUMNS)
    with pytest.raises(ValueError, match=rf"line 3: {column} is empty"):
        load_manifest(path)


@pytest.mark.parametrize("column", ["sha256", "track_id", "file"])
def test_t_ev_09_rejects_a_duplicate(tmp_path: Path, column: str) -> None:
    rows = [_row(1), _row(2), _row(3, **{column: _row(1)[column]})]
    path = _write_rows(tmp_path / "m.csv", rows, MANIFEST_COLUMNS)
    with pytest.raises(ValueError, match=rf"line 4: {column} .* repeats line 2"):
        load_manifest(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"pool": "train"}, "pool must be one of"),
        ({"role": "query"}, "role must be one of"),
        ({"duration_s": "abc"}, "duration_s must be"),
        ({"duration_s": "0"}, "duration_s must be"),
        ({"duration_s": "nan"}, "duration_s must be"),
        ({"sha256": "ABC"}, "sha256 must be 64 lowercase hex"),
        ({"sha256": "G" * 64}, "sha256 must be 64 lowercase hex"),
        ({"file": "/etc/passwd"}, "file must be a relative path"),
        ({"file": "audio/../../x.wav"}, "file must be a relative path"),
        ({"file": "audio\\x.wav"}, "file must be a relative path"),
    ],
)
def test_t_ev_09_rejects_bad_values(tmp_path: Path, change: dict[str, str], message: str) -> None:
    path = _write_rows(tmp_path / "m.csv", [_row(1, **change)], MANIFEST_COLUMNS)
    with pytest.raises(ValueError, match=message):
        load_manifest(path)


def test_t_ev_09_rejects_wrong_columns_and_empty_files(tmp_path: Path) -> None:
    missing = _write_rows(tmp_path / "a.csv", [], MANIFEST_COLUMNS[:-1])
    with pytest.raises(ValueError, match="columns must be"):
        load_manifest(missing)
    extra = _write_rows(tmp_path / "b.csv", [], (*MANIFEST_COLUMNS, "extra"))
    with pytest.raises(ValueError, match="columns must be"):
        load_manifest(extra)
    empty = _write_rows(tmp_path / "c.csv", [], MANIFEST_COLUMNS)
    with pytest.raises(ValueError, match="has no tracks"):
        load_manifest(empty)
    with pytest.raises(FileNotFoundError):
        load_manifest(tmp_path / "absent.csv")


def test_verify_files_accepts_matching_files_and_names_bad_ones(tmp_path: Path) -> None:
    (tmp_path / "audio").mkdir()
    good, changed = tmp_path / "audio" / "a.wav", tmp_path / "audio" / "b.wav"
    good.write_bytes(b"first")
    changed.write_bytes(b"second")
    tracks = [
        _track(1, file="audio/a.wav", sha256=file_sha256(good)),
        _track(2, file="audio/b.wav", sha256=_sha(99)),
        _track(3, file="audio/c.wav"),
    ]
    verify_files(tracks[:1], tmp_path)
    with pytest.raises(ValueError, match="2 of 3") as info:
        verify_files(tracks, tmp_path)
    assert "audio/b.wav has SHA-256" in str(info.value)
    assert "audio/c.wav is missing" in str(info.value)
    assert file_sha256(good) == hashlib.sha256(b"first").hexdigest()


# ------------------------------------------------------------------------ T-EV-08 split
def _catalogue(n: int) -> list[tuple[str, str]]:
    genres = ("rock", "jazz", "electronic", "", "folk")
    return [(f"t{i:04d}", genres[i % 7 % len(genres)]) for i in range(n)]


@pytest.mark.parametrize("n", [400, 401, 37])
def test_t_ev_08_split_is_balanced(n: int) -> None:
    tracks = _catalogue(n)
    split = split_tracks(tracks)
    assert set(split) == {track_id for track_id, _ in tracks}  # every track, once
    pools = Counter(pool for pool, _ in split.values())
    assert abs(pools["dev"] - pools["test"]) <= 1
    for pool in ("dev", "test"):
        unknown = sum(1 for p, r in split.values() if p == pool and r == "unknown")
        assert unknown == pools[pool] // dataset.UNKNOWN_EVERY  # every fifth is unknown
    genre_of = dict(tracks)
    for genre in set(genre_of.values()):
        counts = Counter(split[t][0] for t, g in genre_of.items() if g == genre)
        assert abs(counts["dev"] - counts["test"]) <= 1 + 1  # alternation crosses groups


def test_t_ev_08_exact_proportions_for_four_hundred_tracks() -> None:
    split = split_tracks(_catalogue(400))
    counts = Counter(split.values())
    assert counts == {
        ("dev", "library"): 160,
        ("dev", "unknown"): 40,
        ("test", "library"): 160,
        ("test", "unknown"): 40,
    }


def test_t_ev_08_split_is_reproducible_and_ignores_input_order() -> None:
    tracks = _catalogue(120)
    first = split_tracks(tracks)
    assert split_tracks(list(reversed(tracks))) == first
    assert split_tracks(tracks, SPLIT_SEED) == first
    assert split_tracks(tracks, SPLIT_SEED + 1) != first


def test_split_rejects_duplicates_and_bad_seeds() -> None:
    with pytest.raises(ValueError, match="appears twice"):
        split_tracks([("a", ""), ("a", "x")])
    for seed in (-1, True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            split_tracks([("a", "")], seed)  # type: ignore[arg-type]


# ------------------------------------------------------------------------ T-EV-07 queries
def _music(seconds: float = 30.0, seed: int = 0) -> np.ndarray:
    return 0.5 * np.random.default_rng(seed).standard_normal(round(seconds * FS))


def test_t_ev_07_same_seed_gives_the_same_queries() -> None:
    signal = _music()
    first = make_queries("t001", signal, FS, LENGTHS, 5, seed=42)
    second = make_queries("t001", signal.copy(), FS, LENGTHS, 5, seed=42)
    assert first == second
    assert queries_digest(first.queries) == queries_digest(second.queries)
    other = make_queries("t001", signal, FS, LENGTHS, 5, seed=43)
    assert queries_digest(other.queries) != queries_digest(first.queries)


def test_t_ev_07_tracks_get_their_own_excerpts() -> None:
    signal = _music()
    a = make_queries("t001", signal, FS, LENGTHS, 5, seed=42)
    b = make_queries("t002", signal, FS, LENGTHS, 5, seed=42)
    assert [q.start_sample for q in a.queries] != [q.start_sample for q in b.queries]


def test_queries_cover_every_length_inside_the_track() -> None:
    signal = _music()
    plan = make_queries("t001", signal, FS, LENGTHS, 5, seed=7)
    assert plan.skipped == ()
    assert [(q.length_s, q.index) for q in plan.queries] == [
        (length, i) for length in LENGTHS for i in range(5)
    ]
    for query in plan.queries:
        assert query.sample_rate == FS
        assert 0 <= query.start_sample <= signal.size - round(query.length_s * FS)
    assert len({q.seed for q in plan.queries}) == len(plan.queries)


def test_silent_excerpts_are_drawn_again() -> None:
    signal = _music()
    signal[: signal.size // 2] = 0.0  # the first 15 s are silent
    plan = make_queries("t001", signal, FS, (2.0,), 20, seed=1)
    assert plan.skipped == ()
    for query in plan.queries:
        excerpt = signal[query.start_sample : query.start_sample + round(2.0 * FS)]
        rms_db = 20 * np.log10(np.sqrt(np.mean(excerpt**2)))
        assert rms_db >= dataset.MIN_QUERY_LEVEL_DBFS


def test_a_silent_track_is_skipped_after_the_redraws(monkeypatch: pytest.MonkeyPatch) -> None:
    draws: list[int] = []
    original = dataset._draw_start

    def counting(samples: np.ndarray, n: int, rng: np.random.Generator) -> int | None:
        draws.append(n)
        return original(samples, n, rng)

    monkeypatch.setattr(dataset, "_draw_start", counting)
    plan = make_queries("t001", np.zeros(FS * 10), FS, (2.0,), 3, seed=1)
    assert plan.queries == ()
    assert [s.reason for s in plan.skipped] == [SKIP_SILENT] * 3
    assert len(draws) == 3


def test_draw_start_tries_one_plus_max_redraws_times() -> None:
    rng = np.random.default_rng(0)
    calls = 0

    class Counting:
        def integers(self, high: int) -> int:
            nonlocal calls
            calls += 1
            return int(rng.integers(high))

    assert dataset._draw_start(np.zeros(1000), 10, Counting()) is None  # type: ignore[arg-type]
    assert calls == 1 + MAX_REDRAWS


def test_a_track_shorter_than_the_excerpt_is_skipped() -> None:
    plan = make_queries("t001", _music(4.0), FS, (5.0, 2.0), 2, seed=1)
    assert [(s.length_s, s.reason) for s in plan.skipped] == [(5.0, SKIP_TOO_SHORT)] * 2
    assert [q.length_s for q in plan.queries] == [2.0, 2.0]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"signal": np.zeros((10, 2))}, "1-D"),
        ({"signal": np.zeros(0)}, "1-D"),
        ({"sample_rate": 0}, "sample_rate"),
        ({"lengths": ()}, "lengths"),
        ({"lengths": (5.0, -1.0)}, "lengths"),
        ({"per_length": 0}, "per_length"),
        ({"seed": -3}, "seed"),
    ],
)
def test_make_queries_rejects_bad_arguments(args: dict[str, object], message: str) -> None:
    call: dict[str, object] = {
        "track_id": "t",
        "signal": _music(3.0),
        "sample_rate": FS,
        "lengths": (2.0,),
        "per_length": 1,
        "seed": 1,
    }
    call.update(args)
    with pytest.raises(ValueError, match=message):
        make_queries(**call)  # type: ignore[arg-type]


def test_starts_never_run_past_the_end() -> None:
    n_excerpt = round(2.0 * FS)
    signal = _music(seconds=(n_excerpt + 1) / FS)  # exactly two valid starts: 0 and 1
    plan = make_queries("t001", signal, FS, (2.0,), 40, seed=3)
    assert {q.start_sample for q in plan.queries} == {0, 1}
