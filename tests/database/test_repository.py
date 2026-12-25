"""Tests for ``FingerprintRepository`` (docs/08 section 9.7; docs/06; docs/07 section 7).

Lookup tests (T-DB-10…13) are in ``test_lookup.py``; the migration runner is tested in
``test_migrations.py``. Raw SQL appears here only to inspect or tamper with a database.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sonic_fingerprint
from sonic_fingerprint.config import FingerprintConfig, LibraryConfig
from sonic_fingerprint.database import repository as repository_module
from sonic_fingerprint.database.repository import BUSY_TIMEOUT_MS, FingerprintRepository
from sonic_fingerprint.errors import (
    ConfigMismatchError,
    DatabaseBusyError,
    DatabaseError,
    DuplicateSongError,
    SchemaVersionError,
    SongNotFoundError,
)
from sonic_fingerprint.models import Fingerprint, Song

FP_CONFIG = FingerprintConfig()
LIBRARY = LibraryConfig()
OTHER_CONFIG = FingerprintConfig(fan_out=FP_CONFIG.fan_out + 1)
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
SYNCHRONOUS_NORMAL = 1  # PRAGMA synchronous value of NORMAL (sqlite.org/pragma.html)

FingerprintFactory = Callable[..., Fingerprint]
ShaFactory = Callable[[object], str]


def _add(
    repo: FingerprintRepository,
    fingerprint: Fingerprint,
    sha256: str,
    *,
    title: str = "Song",
    artist: str = "Artist",
    file_path: str | None = None,
    duration_s: float = 60.0,
) -> Song:
    return repo.add_song(
        title=title,
        artist=artist,
        file_path=file_path,
        duration_s=duration_s,
        content_sha256=sha256,
        fingerprint=fingerprint,
    )


def _scalar(repo: FingerprintRepository, sql: str, params: tuple[Any, ...] = ()) -> Any:
    return repo._conn.execute(sql, params).fetchone()[0]


def _row_count(repo: FingerprintRepository, song_id: int | None = None) -> int:
    if song_id is None:
        return int(_scalar(repo, "SELECT COUNT(*) FROM fingerprints"))
    return int(_scalar(repo, "SELECT COUNT(*) FROM fingerprints WHERE song_id = ?", (song_id,)))


def _song_count(repo: FingerprintRepository) -> int:
    return int(_scalar(repo, "SELECT COUNT(*) FROM songs"))


# --------------------------------------------------------------------- T-DB-01
def test_new_database_has_schema_v1_and_pragmas(repo: FingerprintRepository) -> None:
    """T-DB-01: a new file has schema 1, the tables and indexes, and the docs/06 §5 pragmas."""
    names = {
        str(row[0])
        for row in repo._conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','index')"
        )
    }
    assert {"meta", "songs", "fingerprints"} <= names
    assert {"idx_fingerprints_hash_cover", "idx_fingerprints_song"} <= names
    assert _scalar(repo, "PRAGMA user_version") == 1
    assert _scalar(repo, "PRAGMA foreign_keys") == 1
    assert _scalar(repo, "PRAGMA journal_mode") == "wal"
    assert _scalar(repo, "PRAGMA synchronous") == SYNCHRONOUS_NORMAL
    assert _scalar(repo, "PRAGMA busy_timeout") == BUSY_TIMEOUT_MS


def test_new_database_writes_the_meta_rows(repo: FingerprintRepository) -> None:
    """docs/06 §3.1: the configuration, its id, creation time, and package version."""
    meta = dict(repo._conn.execute("SELECT key, value FROM meta").fetchall())
    assert meta["fingerprint_config"] == FP_CONFIG.canonical_json()
    assert meta["fingerprint_config_id"] == FP_CONFIG.config_id
    assert TIMESTAMP.match(meta["created_at"])
    assert meta["created_by_version"] == sonic_fingerprint.__version__
    assert len(meta) == 4


def test_new_database_logs_its_creation(db_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=repository_module.__name__):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY).close()
    assert any("created library" in r.getMessage() for r in caplog.records)


def test_open_creates_missing_parent_folders(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "library.sqlite3"
    FingerprintRepository.open(path, FP_CONFIG, LIBRARY).close()
    assert path.is_file()


def test_open_without_create_rejects_a_missing_file(db_path: Path) -> None:
    with pytest.raises(DatabaseError, match="does not exist"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY, create=False)
    assert not db_path.exists()


def test_open_accepts_an_empty_file_as_a_new_library(db_path: Path) -> None:
    db_path.touch()
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY, create=False) as repo:
        assert repo.stats().schema_version == 1


def test_open_rejects_a_directory(tmp_path: Path) -> None:
    with pytest.raises(DatabaseError):
        FingerprintRepository.open(tmp_path, FP_CONFIG, LIBRARY)


def test_open_reports_a_parent_that_cannot_be_created(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("not a folder", encoding="utf-8")
    with pytest.raises(DatabaseError):
        FingerprintRepository.open(blocker / "library.sqlite3", FP_CONFIG, LIBRARY)


def test_open_rejects_a_non_sqlite_file_without_changing_it(db_path: Path) -> None:
    db_path.write_bytes(b"this is not a database at all, just bytes " * 50)
    before = db_path.read_bytes()
    with pytest.raises(DatabaseError, match="not a Sonic Fingerprint library"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert db_path.read_bytes() == before


def _foreign_database(path: Path, *, user_version: int = 0) -> bytes:
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE other (x INTEGER)")
    conn.execute("INSERT INTO other VALUES (1)")
    conn.execute(f"PRAGMA user_version = {user_version}")
    conn.commit()
    conn.close()
    return path.read_bytes()


@pytest.mark.parametrize("user_version", [0, 1])
def test_open_rejects_another_applications_database(db_path: Path, user_version: int) -> None:
    """A foreign SQLite file is identified before any write: it is not switched to WAL."""
    before = _foreign_database(db_path, user_version=user_version)
    with pytest.raises(DatabaseError, match="not a Sonic Fingerprint library"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert db_path.read_bytes() == before
    assert not db_path.with_name(db_path.name + "-wal").exists()


def test_open_rejects_a_library_without_a_config_id(db_path: Path) -> None:
    FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY).close()
    conn = sqlite3.connect(db_path)
    conn.execute("DELETE FROM meta WHERE key = 'fingerprint_config_id'")
    conn.commit()
    conn.close()
    with pytest.raises(DatabaseError, match="no fingerprint_config_id"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)


def test_open_reports_busy_when_another_connection_locks_the_file(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock held while the file is being identified is busy, not "not a library"."""
    monkeypatch.setattr(repository_module, "BUSY_TIMEOUT_MS", 50)
    holder = sqlite3.connect(db_path, isolation_level=None)  # rollback journal, not WAL
    holder.execute("CREATE TABLE t (x INTEGER)")
    holder.execute("BEGIN EXCLUSIVE")
    try:
        with pytest.raises(DatabaseBusyError, match="locked by another connection"):
            FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_memory_database_ignores_create_false() -> None:
    with FingerprintRepository.open(":memory:", FP_CONFIG, LIBRARY, create=False) as repo:
        assert repo.stats().n_songs == 0


def test_methods_fail_with_database_error_after_close(repo: FingerprintRepository) -> None:
    repo.close()
    repo.close()  # closing twice is allowed
    with pytest.raises(DatabaseError):
        repo.list_songs()


# --------------------------------------------------------------------- T-DB-02/03
def test_add_song_round_trips_through_every_getter(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-02: ``add_song`` returns what ``get_song``, ``list_songs``, ``get_songs`` return."""
    fp = make_fingerprint(500, seed=1)
    song = _add(repo, fp, sha(1), title="Título", artist="", file_path="/music/a b.flac")
    assert song == repo.get_song(song.id)
    assert repo.list_songs() == [song]
    assert repo.get_songs([song.id]) == {song.id: song}
    assert (song.title, song.artist, song.file_path) == ("Título", "", "/music/a b.flac")
    assert song.n_fingerprints == len(fp)
    assert TIMESTAMP.match(song.created_at)


def test_list_songs_is_ordered_by_id(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    songs = [_add(repo, make_fingerprint(50, seed=i), sha(i), title=f"S{i}") for i in range(5)]
    assert [s.id for s in repo.list_songs()] == sorted(s.id for s in songs)


def test_get_songs_omits_missing_ids_and_ignores_duplicates(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    a = _add(repo, make_fingerprint(50, seed=1), sha(1), title="A")
    b = _add(repo, make_fingerprint(50, seed=2), sha(2), title="B")
    assert repo.get_songs([b.id, 999, a.id, b.id]) == {a.id: a, b.id: b}
    assert repo.get_songs([]) == {}


def test_get_songs_chunks_long_id_lists(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    small_chunks = LibraryConfig(lookup_chunk_size=2)
    with FingerprintRepository.open(db_path, FP_CONFIG, small_chunks) as repo:
        ids = [_add(repo, make_fingerprint(20, seed=i), sha(i), title=f"S{i}").id for i in range(5)]
        assert sorted(repo.get_songs(ids)) == ids


def test_n_fingerprints_equals_the_stored_row_count(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-03."""
    a = _add(repo, make_fingerprint(700, seed=1), sha(1), title="A")
    b = _add(repo, make_fingerprint(300, seed=2), sha(2), title="B")
    for song in (a, b):
        assert repo.get_song(song.id).n_fingerprints == _row_count(repo, song.id)


def test_stored_rows_equal_the_fingerprint(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """Rows are stored exactly, across several ``executemany`` chunks."""
    fp = make_fingerprint(1000, seed=3)
    with FingerprintRepository.open(db_path, FP_CONFIG, LibraryConfig(insert_chunk_size=64)) as r:
        song = _add(r, fp, sha(3))
        rows = np.array(
            r._conn.execute(
                "SELECT anchor_frame, hash FROM fingerprints WHERE song_id = ? "
                "ORDER BY anchor_frame, hash",
                (song.id,),
            ).fetchall()
        )
    np.testing.assert_array_equal(rows[:, 0], fp.anchor_frames)
    np.testing.assert_array_equal(rows[:, 1], fp.hashes)


def test_get_song_unknown_id_raises_song_not_found(repo: FingerprintRepository) -> None:
    with pytest.raises(SongNotFoundError, match="no song with id 42") as info:
        repo.get_song(42)
    assert info.value.song_id == 42


# --------------------------------------------------------------------- T-DB-04
def test_data_persists_after_reopening(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-04."""
    fp = make_fingerprint(400, seed=4)
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo:
        song = _add(repo, fp, sha(4))
        hits_before = repo.lookup(fp.hashes.astype(np.int64))
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY, create=False) as repo:
        assert repo.list_songs() == [song]
        hits_after = repo.lookup(fp.hashes.astype(np.int64))
    for name in ("hashes", "song_ids", "anchor_frames"):
        np.testing.assert_array_equal(getattr(hits_after, name), getattr(hits_before, name))


# --------------------------------------------------------------------- T-DB-05/06
def test_duplicate_sha256_raises_with_the_existing_id(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-05 (the ``skip`` policy is applied by ``Recognizer``, Phase 08)."""
    first = _add(repo, make_fingerprint(200, seed=5), sha(5))
    rows = _row_count(repo)
    with pytest.raises(DuplicateSongError, match=f"already registered as song id {first.id}") as e:
        _add(repo, make_fingerprint(300, seed=6), sha(5), title="Other")
    assert e.value.existing_song_id == first.id
    assert repo.list_songs() == [first]
    assert _row_count(repo) == rows
    assert not repo._conn.in_transaction


def test_find_by_sha256(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    song = _add(repo, make_fingerprint(100, seed=7), sha(7))
    assert repo.find_by_sha256(sha(7)) == song
    assert repo.find_by_sha256(sha(8)) is None


def test_same_title_and_artist_with_different_audio_is_allowed_and_warned(
    repo: FingerprintRepository,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """T-DB-06: the comparison ignores ASCII case."""
    first = _add(repo, make_fingerprint(100, seed=1), sha(1), title="Live Song", artist="Band")
    with caplog.at_level(logging.WARNING, logger=repository_module.__name__):
        second = _add(repo, make_fingerprint(100, seed=2), sha(2), title="LIVE song", artist="band")
    assert second.id != first.id
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert f"[{first.id}]" in warnings[0].getMessage()


def test_different_titles_or_a_rejected_duplicate_log_no_warning(
    repo: FingerprintRepository,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _add(repo, make_fingerprint(100, seed=1), sha(1), title="A", artist="X")
    with caplog.at_level(logging.WARNING, logger=repository_module.__name__):
        _add(repo, make_fingerprint(100, seed=2), sha(2), title="B", artist="X")
        _add(repo, make_fingerprint(100, seed=3), sha(3), title="A", artist="Y")
        with pytest.raises(DuplicateSongError):
            _add(repo, make_fingerprint(100, seed=4), sha(1), title="A", artist="X")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


# --------------------------------------------------------------------- T-DB-07
def test_remove_song_cascades_to_its_fingerprints(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-07."""
    fp_a = make_fingerprint(300, seed=1)
    a = _add(repo, fp_a, sha(1), title="A")
    b = _add(repo, make_fingerprint(200, seed=2), sha(2), title="B")
    repo.remove_song(a.id)
    assert repo.list_songs() == [b]
    assert _row_count(repo, a.id) == 0
    assert _row_count(repo) == b.n_fingerprints
    assert a.id not in repo.lookup(fp_a.hashes.astype(np.int64)).song_ids


def test_remove_unknown_song_raises_and_changes_nothing(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    song = _add(repo, make_fingerprint(100, seed=1), sha(1))
    with pytest.raises(SongNotFoundError) as info:
        repo.remove_song(song.id + 1)
    assert info.value.song_id == song.id + 1
    assert repo.list_songs() == [song]
    assert not repo._conn.in_transaction


# --------------------------------------------------------------------- T-DB-08
def test_failure_mid_insert_leaves_no_trace(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-08: a row rejected by SQLite in a later chunk rolls back the whole song."""
    fp = make_fingerprint(500, seed=8)
    poisoned_frame = int(fp.anchor_frames[400])
    with FingerprintRepository.open(db_path, FP_CONFIG, LibraryConfig(insert_chunk_size=100)) as r:
        r._conn.execute(
            "CREATE TRIGGER poison BEFORE INSERT ON fingerprints "
            f"WHEN NEW.anchor_frame = {poisoned_frame} BEGIN SELECT RAISE(ABORT, 'poison'); END"
        )
        with pytest.raises(DatabaseError, match="poison"):
            _add(r, fp, sha(8))
        assert _song_count(r) == 0
        assert _row_count(r) == 0
        assert not r._conn.in_transaction
        r._conn.execute("DROP TRIGGER poison")
        assert _add(r, fp, sha(8)).n_fingerprints == len(fp)  # still usable afterwards


class _InterruptingConnection:
    """Wraps a connection; the second ``executemany`` raises ``KeyboardInterrupt``."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self.calls = 0

    def executemany(self, sql: str, rows: Any) -> sqlite3.Cursor:
        self.calls += 1
        if self.calls == 2:
            raise KeyboardInterrupt
        return self._conn.executemany(sql, rows)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def test_interrupt_mid_insert_leaves_no_trace(
    db_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-08: ``KeyboardInterrupt`` between chunks rolls back and propagates."""
    fp = make_fingerprint(500, seed=9)
    with FingerprintRepository.open(db_path, FP_CONFIG, LibraryConfig(insert_chunk_size=100)) as r:
        real = r._conn
        wrapper = _InterruptingConnection(real)
        r._conn = wrapper  # type: ignore[assignment]
        with pytest.raises(KeyboardInterrupt):
            _add(r, fp, sha(9))
        r._conn = real
        assert wrapper.calls == 2
        assert _song_count(r) == 0
        assert _row_count(r) == 0
        assert not real.in_transaction


# --------------------------------------------------------------------- T-DB-09
def test_foreign_key_is_enforced(repo: FingerprintRepository) -> None:
    """T-DB-09."""
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        repo._conn.execute(
            "INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (12345, 1, 1)"
        )


# --------------------------------------------------------------------- T-DB-14
def test_open_with_a_different_config_raises_config_mismatch(db_path: Path) -> None:
    """T-DB-14: the error names both ids, and the file is not changed."""
    FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY).close()
    before = db_path.read_bytes()
    with pytest.raises(ConfigMismatchError) as info:
        FingerprintRepository.open(db_path, OTHER_CONFIG, LIBRARY)
    assert info.value.db_config_id == FP_CONFIG.config_id
    assert info.value.active_config_id == OTHER_CONFIG.config_id
    assert FP_CONFIG.config_id in str(info.value)
    assert OTHER_CONFIG.config_id in str(info.value)
    assert db_path.read_bytes() == before


def test_open_a_newer_schema_raises_schema_version_error(db_path: Path) -> None:
    """T-DB-14: a database from a newer version is never modified."""
    FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY).close()
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA user_version = 2")
    conn.close()
    before = db_path.read_bytes()
    with pytest.raises(SchemaVersionError, match="newer version"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert db_path.read_bytes() == before


def test_add_song_rejects_a_fingerprint_from_another_config(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    fp = make_fingerprint(100, seed=1, config_id=OTHER_CONFIG.config_id)
    with pytest.raises(ConfigMismatchError) as info:
        _add(repo, fp, sha(1))
    assert info.value.db_config_id == FP_CONFIG.config_id
    assert info.value.active_config_id == OTHER_CONFIG.config_id
    assert _song_count(repo) == 0


def test_add_song_rejects_an_empty_fingerprint(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    empty = make_fingerprint(0, seed=1)
    with pytest.raises(ValueError, match="empty fingerprint"):
        _add(repo, empty, sha(1))
    assert _song_count(repo) == 0


# --------------------------------------------------------------------- T-DB-16
def test_verify_integrity_passes_on_a_healthy_library(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-16: six checks, in the order of docs/06 §10."""
    _add(repo, make_fingerprint(300, seed=1), sha(1))
    report = repo.verify_integrity()
    assert report.ok
    assert [c.name for c in report.checks] == [
        "integrity_check",
        "foreign_key_check",
        "n_fingerprints",
        "orphan_fingerprints",
        "config_id",
        "schema_version",
    ]
    assert all(c.passed for c in report.checks)


def _failed(repo: FingerprintRepository) -> dict[str, str]:
    report = repo.verify_integrity()
    failed = {c.name: c.detail for c in report.checks if not c.passed}
    assert report.ok == (not failed)
    return failed


def test_verify_integrity_detects_a_tampered_count(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-16: the offending song id is reported; nothing is repaired."""
    _add(repo, make_fingerprint(100, seed=1), sha(1), title="A")
    b = _add(repo, make_fingerprint(100, seed=2), sha(2), title="B")
    repo._conn.execute("UPDATE songs SET n_fingerprints = n_fingerprints + 1 WHERE id = ?", (b.id,))
    failed = _failed(repo)
    assert set(failed) == {"n_fingerprints"}
    assert f"[{b.id}]" in failed["n_fingerprints"]
    assert not repo.verify_integrity().ok
    assert repo.get_song(b.id).n_fingerprints == b.n_fingerprints + 1


def test_verify_integrity_detects_orphan_rows(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    _add(repo, make_fingerprint(100, seed=1), sha(1))
    repo._conn.execute("PRAGMA foreign_keys = OFF")
    repo._conn.execute("INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (777, 5, 5)")
    repo._conn.execute("PRAGMA foreign_keys = ON")
    failed = _failed(repo)
    assert set(failed) == {"foreign_key_check", "orphan_fingerprints"}
    assert "[777]" in failed["orphan_fingerprints"]


def test_verify_integrity_detects_a_tampered_configuration(repo: FingerprintRepository) -> None:
    repo._conn.execute(
        "UPDATE meta SET value = ? WHERE key = 'fingerprint_config'",
        (OTHER_CONFIG.canonical_json(),),
    )
    assert set(_failed(repo)) == {"config_id"}
    repo._conn.execute("DELETE FROM meta WHERE key = 'fingerprint_config'")
    assert "missing" in _failed(repo)["config_id"]


def test_verify_integrity_reports_sqlites_own_integrity_check(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """``PRAGMA integrity_check`` re-verifies CHECK constraints a raw write bypassed."""
    song = _add(repo, make_fingerprint(50, seed=1), sha(1))
    repo._conn.execute("PRAGMA ignore_check_constraints = ON")
    repo._conn.execute(
        "INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (?, ?, 0)",
        (song.id, 2**31),
    )
    repo._conn.execute("PRAGMA ignore_check_constraints = OFF")
    failed = _failed(repo)
    assert "CHECK constraint failed" in failed["integrity_check"]
    assert set(failed) == {"integrity_check", "n_fingerprints"}


def test_verify_integrity_detects_a_wrong_schema_version(repo: FingerprintRepository) -> None:
    repo._conn.execute("PRAGMA user_version = 9")
    assert set(_failed(repo)) == {"schema_version"}


# --------------------------------------------------------------------- T-DB-17
def test_memory_database_works(make_fingerprint: FingerprintFactory, sha: ShaFactory) -> None:
    """T-DB-17: no file, no WAL, ``db_size_bytes`` is ``None``; lookups sorted."""
    fp = make_fingerprint(400, seed=1)
    with FingerprintRepository.open(":memory:", FP_CONFIG, LIBRARY) as repo:
        song = _add(repo, fp, sha(1))
        _add(repo, make_fingerprint(400, seed=2), sha(2), title="B")
        hits = repo.lookup(fp.hashes.astype(np.int64))
        stats = repo.stats()
        assert _scalar(repo, "PRAGMA journal_mode") == "memory"
        assert _scalar(repo, "PRAGMA foreign_keys") == 1
    keys = np.stack([hits.hashes, hits.song_ids, hits.anchor_frames])
    assert np.all(np.diff(hits.hashes) >= 0)
    assert np.array_equal(keys[:, np.lexsort(keys[::-1])], keys)
    assert song.id in hits.song_ids
    assert stats.db_size_bytes is None
    assert stats.n_songs == 2


def test_stats_summarises_the_library(
    repo: FingerprintRepository, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    empty = repo.stats()
    assert (empty.n_songs, empty.n_fingerprints, empty.total_duration_s) == (0, 0, 0.0)
    a = _add(repo, make_fingerprint(300, seed=1), sha(1), duration_s=30.5)
    b = _add(repo, make_fingerprint(200, seed=2), sha(2), duration_s=12.25)
    stats = repo.stats()
    assert stats.n_songs == 2
    assert stats.n_fingerprints == a.n_fingerprints + b.n_fingerprints
    assert stats.total_duration_s == pytest.approx(42.75, abs=1e-9)  # exact binary fractions
    assert stats.schema_version == 1
    assert stats.config_id == FP_CONFIG.config_id
    page_size = int(_scalar(repo, "PRAGMA page_size"))
    assert stats.db_size_bytes == page_size * int(_scalar(repo, "PRAGMA page_count"))
    assert stats.db_size_bytes is not None
    assert empty.db_size_bytes is not None
    assert stats.db_size_bytes > empty.db_size_bytes


# --------------------------------------------------------------------- T-DB-18
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("title", ""),
        ("title", "   "),
        ("duration_s", 0.0),
        ("duration_s", -1.0),
        ("content_sha256", "abc"),
    ],
)
def test_check_constraints_reject_bad_songs(
    repo: FingerprintRepository,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    field: str,
    value: object,
) -> None:
    """T-DB-18: the song is rejected and nothing is stored."""
    arguments: dict[str, Any] = {
        "title": "T",
        "artist": "A",
        "file_path": None,
        "duration_s": 10.0,
        "content_sha256": sha(1),
        "fingerprint": make_fingerprint(50, seed=1),
    }
    arguments[field] = value
    with pytest.raises(DatabaseError, match="CHECK constraint failed"):
        repo.add_song(**arguments)
    assert (_song_count(repo), _row_count(repo)) == (0, 0)
    assert not repo._conn.in_transaction


@pytest.mark.parametrize(("hash_value", "frame"), [(-1, 0), (2**31, 0), (0, -1)])
def test_check_constraints_reject_out_of_range_rows(
    repo: FingerprintRepository,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    hash_value: int,
    frame: int,
) -> None:
    """T-DB-18: the schema itself rejects hashes outside [0, 2**31) and negative frames."""
    song = _add(repo, make_fingerprint(50, seed=1), sha(1))
    with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
        repo._conn.execute(
            "INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (?, ?, ?)",
            (song.id, hash_value, frame),
        )


# --------------------------------------------------------------------- T-DB-19
def test_reader_works_while_a_writer_holds_a_transaction(
    db_path: Path,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T-DB-19: WAL readers see the last committed state; a second writer gets busy.

    The busy timeout is shortened so the test runs in the fast suite.
    """
    monkeypatch.setattr(repository_module, "BUSY_TIMEOUT_MS", 50)
    fp = make_fingerprint(200, seed=1)
    with (
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as writer,
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as reader,
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as second_writer,
    ):
        committed = _add(writer, fp, sha(1))
        writer._conn.execute("BEGIN IMMEDIATE")
        writer._conn.execute("DELETE FROM songs")
        assert reader.list_songs() == [committed]
        assert len(reader.lookup(fp.hashes.astype(np.int64)).hashes) >= len(fp)
        with pytest.raises(DatabaseBusyError, match="locked by another connection"):
            _add(second_writer, make_fingerprint(50, seed=2), sha(2), title="B")
        assert not second_writer._conn.in_transaction
        writer._conn.execute("ROLLBACK")
        assert _add(second_writer, make_fingerprint(50, seed=2), sha(2), title="B").id > 0


# --------------------------------------------------------------------- T-DB-20
def test_paths_with_spaces_and_unicode(
    tmp_path: Path, make_fingerprint: FingerprintFactory, sha: ShaFactory
) -> None:
    """T-DB-20."""
    path = tmp_path / "my library ✓ é" / "bibliothèque 音楽.sqlite3"
    with FingerprintRepository.open(path, FP_CONFIG, LIBRARY) as repo:
        song = _add(repo, make_fingerprint(100, seed=1), sha(1), file_path=str(path))
    assert path.is_file()
    with FingerprintRepository.open(str(path), FP_CONFIG, LIBRARY, create=False) as repo:
        assert repo.get_song(song.id) == song
