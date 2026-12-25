"""Tests for the migration runner in ``FingerprintRepository.open`` (docs/06 section 8).

Schema 2 does not exist until Phase 11, so these tests pretend it does: they raise
``SCHEMA_VERSION`` and add a small ``002`` script. T-DB-15 (the real v1 to v2 migration)
belongs to Phase 11.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from sonic_fingerprint.config import FingerprintConfig, LibraryConfig
from sonic_fingerprint.database import repository as repository_module
from sonic_fingerprint.database import schema
from sonic_fingerprint.database.repository import FingerprintRepository
from sonic_fingerprint.errors import DatabaseError
from sonic_fingerprint.models import Fingerprint, Song

FP_CONFIG = FingerprintConfig()
LIBRARY = LibraryConfig()
GOOD_002 = "CREATE TABLE extra (x INTEGER NOT NULL);\nCREATE INDEX idx_extra ON extra (x);\n"
BAD_002 = "CREATE TABLE extra (x INTEGER);\nCREATE TABLE songs (x INTEGER);\n"  # songs exists

FingerprintFactory = Callable[..., Fingerprint]
ShaFactory = Callable[[object], str]


def _pretend_schema_2(monkeypatch: pytest.MonkeyPatch, sql_002: str) -> None:
    """Make the code believe schema 2 exists, with ``sql_002`` as its script."""
    real = schema.load_migrations()
    fake = (*real, schema.Migration(version=2, name="002_test.sql", sql=sql_002))
    monkeypatch.setattr(schema, "SCHEMA_VERSION", 2)
    monkeypatch.setattr(schema, "load_migrations", lambda: fake)


def _v1_library(path: Path, fp: Fingerprint, sha256: str) -> Song:
    with FingerprintRepository.open(path, FP_CONFIG, LIBRARY) as repo:
        return repo.add_song(
            title="Kept",
            artist="Artist",
            file_path=None,
            duration_s=30.0,
            content_sha256=sha256,
            fingerprint=fp,
        )


def _user_version(path: Path) -> int:
    conn = sqlite3.connect(path)
    try:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])
    finally:
        conn.close()


def _tables(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    finally:
        conn.close()
    return {str(r[0]) for r in rows}


def test_upgrade_backs_up_applies_the_script_and_keeps_data(
    db_path: Path,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    song = _v1_library(db_path, make_fingerprint(300, seed=1), sha(1))
    _pretend_schema_2(monkeypatch, GOOD_002)
    with (
        caplog.at_level(logging.INFO, logger=repository_module.__name__),
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo,
    ):
        assert repo.list_songs() == [song]
        assert repo.stats().schema_version == 2
        assert repo.verify_integrity().ok
    assert "extra" in _tables(db_path)
    backup = db_path.with_name(db_path.name + ".bak-v1")
    assert _user_version(backup) == 1
    assert "extra" not in _tables(backup)
    messages = [r.getMessage() for r in caplog.records]
    assert any("backed up" in m for m in messages)
    assert any("migrated" in m and "schema 2" in m for m in messages)


def test_upgrade_without_backup_when_disabled(
    db_path: Path,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _v1_library(db_path, make_fingerprint(100, seed=1), sha(1))
    _pretend_schema_2(monkeypatch, GOOD_002)
    no_backup = LibraryConfig(backup_before_migrate=False)
    FingerprintRepository.open(db_path, FP_CONFIG, no_backup).close()
    assert _user_version(db_path) == 2
    assert list(db_path.parent.glob("*.bak-v*")) == []


def test_upgrade_refuses_to_overwrite_an_existing_backup(
    db_path: Path,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _v1_library(db_path, make_fingerprint(100, seed=1), sha(1))
    backup = db_path.with_name(db_path.name + ".bak-v1")
    backup.write_bytes(b"an older backup the owner may still need")
    _pretend_schema_2(monkeypatch, GOOD_002)
    with pytest.raises(DatabaseError, match="already exists"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert backup.read_bytes() == b"an older backup the owner may still need"
    assert _user_version(db_path) == 1


def test_failed_migration_leaves_version_and_data_unchanged(
    db_path: Path,
    make_fingerprint: FingerprintFactory,
    sha: ShaFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """docs/06 section 8: ``user_version`` is set inside the script's transaction."""
    song = _v1_library(db_path, make_fingerprint(200, seed=1), sha(1))
    _pretend_schema_2(monkeypatch, BAD_002)
    with pytest.raises(DatabaseError, match="already exists"):
        FingerprintRepository.open(db_path, FP_CONFIG, LibraryConfig(backup_before_migrate=False))
    assert _user_version(db_path) == 1
    assert "extra" not in _tables(db_path)
    monkeypatch.undo()
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo:
        assert repo.list_songs() == [song]
        assert repo.verify_integrity().ok


def test_failed_creation_leaves_an_empty_file(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new library is created in one transaction: scripts, meta rows, and version."""
    broken = schema.Migration(version=1, name="001_initial.sql", sql="CREATE TABLE meta (k);\n")
    meta_clash = schema.Migration(version=2, name="002_test.sql", sql="CREATE TABLE meta (k);\n")
    monkeypatch.setattr(schema, "SCHEMA_VERSION", 2)
    monkeypatch.setattr(schema, "load_migrations", lambda: (broken, meta_clash))
    with pytest.raises(DatabaseError, match="already exists"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert _user_version(db_path) == 0
    assert _tables(db_path) == set()
    monkeypatch.undo()
    with FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY) as repo:
        assert repo.verify_integrity().ok


def test_failed_meta_insert_rolls_back_the_new_tables(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ``meta`` rows are part of the creation transaction."""
    null_value = "INSERT INTO meta (key, value) SELECT ?, NULL WHERE ? IS NOT NULL"
    monkeypatch.setattr(repository_module, "_INSERT_META", null_value)
    with pytest.raises(DatabaseError, match="NOT NULL"):
        FingerprintRepository.open(db_path, FP_CONFIG, LIBRARY)
    assert _user_version(db_path) == 0
    assert _tables(db_path) == set()
