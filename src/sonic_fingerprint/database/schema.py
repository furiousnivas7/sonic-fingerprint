"""Schema version and the bundled migration scripts (docs/06 section 8).

The SQL lives in ``migrations/NNN_description.sql``, shipped as package data. This module
knows the version number and how to find and order the scripts; it contains no SQL.
``database.repository`` runs them.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources

from sonic_fingerprint.errors import DatabaseError

SCHEMA_VERSION = 1
"""Schema version this code creates and reads: 1 now, 2 after Phase 11 (docs/06 section 8)."""

MIGRATIONS_DIR = "migrations"
"""Folder of migration scripts inside this package (docs/06 section 8)."""

MIGRATION_NAME = re.compile(r"^(?P<number>\d{3})_[a-z0-9_]+\.sql$")
"""Script file name: a three-digit version, an underscore, a lowercase description, ``.sql``."""

MSG_BAD_MIGRATIONS = "bundled migration scripts are broken: {reason}"


@dataclass(frozen=True, slots=True)
class Migration:
    """One migration script.

    Attributes:
        version: Schema version the script produces (its ``NNN`` prefix).
        name: File name, e.g. ``"001_initial.sql"``.
        sql: Script text: DDL only, without ``BEGIN``, ``COMMIT``, or ``PRAGMA user_version``,
            which the runner adds (docs/06 section 8).
    """

    version: int
    name: str
    sql: str


def order_migrations(scripts: Mapping[str, str]) -> tuple[Migration, ...]:
    """Validate migration scripts and return them in version order.

    Args:
        scripts: File name to script text.

    Returns:
        The migrations, versions ``1..N`` in order.

    Raises:
        DatabaseError: A name does not match ``NNN_description.sql``, the versions are not
            exactly ``1..N``, or a script does not end with a complete SQL statement.
    """
    migrations: list[Migration] = []
    for name, sql in scripts.items():
        match = MIGRATION_NAME.match(name)
        if match is None:
            raise DatabaseError(
                MSG_BAD_MIGRATIONS.format(reason=f"{name!r} is not named NNN_description.sql")
            )
        if not sqlite3.complete_statement(sql):
            raise DatabaseError(
                MSG_BAD_MIGRATIONS.format(reason=f"{name} does not end with a complete statement")
            )
        migrations.append(Migration(version=int(match["number"]), name=name, sql=sql))
    migrations.sort(key=lambda m: m.version)
    versions = [m.version for m in migrations]
    if versions != list(range(1, len(versions) + 1)):
        raise DatabaseError(
            MSG_BAD_MIGRATIONS.format(reason=f"versions {versions} are not 1..{len(versions)}")
        )
    return tuple(migrations)


def load_migrations() -> tuple[Migration, ...]:
    """Return the migration scripts bundled with the package, in version order.

    Returns:
        Migrations ``1..SCHEMA_VERSION``.

    Raises:
        DatabaseError: The scripts are misnamed, not numbered ``1..N``, or do not end at
            :data:`SCHEMA_VERSION` (a packaging error).
    """
    directory = resources.files(__package__).joinpath(MIGRATIONS_DIR)
    scripts = {
        entry.name: entry.read_text(encoding="utf-8")
        for entry in directory.iterdir()
        if entry.name.endswith(".sql")
    }
    migrations = order_migrations(scripts)
    last = migrations[-1].version if migrations else 0
    if last != SCHEMA_VERSION:
        raise DatabaseError(
            MSG_BAD_MIGRATIONS.format(
                reason=f"they end at version {last} but SCHEMA_VERSION is {SCHEMA_VERSION}"
            )
        )
    return migrations
