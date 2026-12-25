"""Tests for the schema version and migration discovery (docs/06 section 8).

The runner that applies migrations is tested in ``test_migrations.py``.
"""

from __future__ import annotations

import re

import pytest

from sonic_fingerprint.database import schema
from sonic_fingerprint.errors import DatabaseError

FORBIDDEN_IN_SCRIPTS = re.compile(r"\b(BEGIN|COMMIT|ROLLBACK|user_version)\b", re.IGNORECASE)


def test_bundled_migrations_run_from_1_to_schema_version() -> None:
    migrations = schema.load_migrations()
    assert [m.version for m in migrations] == list(range(1, schema.SCHEMA_VERSION + 1))
    assert migrations[0].name == "001_initial.sql"


def test_initial_migration_creates_the_v1_tables_and_indexes() -> None:
    sql = schema.load_migrations()[0].sql
    for name in (
        "meta",
        "songs",
        "fingerprints",
        "idx_fingerprints_hash_cover",
        "idx_fingerprints_song",
    ):
        assert re.search(rf"CREATE (TABLE|INDEX) {name}\b", sql), name


def test_scripts_leave_transactions_and_the_version_to_the_runner() -> None:
    """docs/06 section 8: a failed script must never advance ``user_version``."""
    for migration in schema.load_migrations():
        code = "\n".join(line.split("--", 1)[0] for line in migration.sql.splitlines())
        assert not FORBIDDEN_IN_SCRIPTS.search(code), migration.name


def test_order_migrations_sorts_by_version() -> None:
    scripts = {"002_b.sql": "SELECT 2;", "001_a.sql": "SELECT 1;"}
    assert [m.name for m in schema.order_migrations(scripts)] == ["001_a.sql", "002_b.sql"]


def test_order_migrations_accepts_no_scripts() -> None:
    assert schema.order_migrations({}) == ()


@pytest.mark.parametrize(
    ("scripts", "reason"),
    [
        ({"1_initial.sql": "SELECT 1;"}, "not named NNN_description.sql"),
        ({"001-initial.sql": "SELECT 1;"}, "not named NNN_description.sql"),
        ({"001_Initial.sql": "SELECT 1;"}, "not named NNN_description.sql"),
        ({"001_a.sql": "SELECT 1;", "003_c.sql": "SELECT 3;"}, r"versions \[1, 3\]"),
        ({"002_b.sql": "SELECT 2;"}, r"versions \[2\]"),
        ({"001_a.sql": "SELECT 1"}, "complete statement"),
    ],
)
def test_order_migrations_rejects_broken_scripts(scripts: dict[str, str], reason: str) -> None:
    with pytest.raises(DatabaseError, match=f"migration scripts are broken: .*{reason}"):
        schema.order_migrations(scripts)


def test_load_migrations_requires_scripts_up_to_schema_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version bump without its script is a packaging error, reported on open."""
    monkeypatch.setattr(schema, "SCHEMA_VERSION", schema.SCHEMA_VERSION + 1)
    with pytest.raises(DatabaseError, match="end at version 1 but SCHEMA_VERSION is 2"):
        schema.load_migrations()
