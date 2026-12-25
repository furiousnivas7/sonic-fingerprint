"""``FingerprintRepository``: songs, fingerprints, and hash lookup (docs/07 section 7).

The only module in the package that contains SQL (docs/02 section 2.1). The schema and
its rules are in docs/06: tables (section 3), connection settings (section 5),
transactions (section 6), duplicates (section 7), migrations (section 8), and integrity
checks (section 10).

Every ``sqlite3`` error leaves this module as a :class:`~sonic_fingerprint.errors.DatabaseError`
(:class:`~sonic_fingerprint.errors.DatabaseBusyError` when the write lock could not be
taken in time).
"""

from __future__ import annotations

import hashlib
import logging
import operator
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.config import (
    CONFIG_ID_HEX_CHARS,
    MAX_HASH_BITS,
    FingerprintConfig,
    LibraryConfig,
)
from sonic_fingerprint.database import schema
from sonic_fingerprint.errors import (
    ConfigMismatchError,
    DatabaseBusyError,
    DatabaseError,
    DuplicateSongError,
    SchemaVersionError,
    SongNotFoundError,
)
from sonic_fingerprint.models import (
    Fingerprint,
    HashHits,
    IntegrityCheck,
    IntegrityReport,
    LibraryStats,
    Song,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
MEMORY_PATH = ":memory:"
"""Path that gives a private in-memory database (docs/07 section 7)."""

BUSY_TIMEOUT_MS = 5000
"""How long a connection waits for another connection's write lock (docs/06 section 5)."""

UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
"""``created_at`` format: ISO-8601 UTC to the second, sortable as text (docs/06 section 5)."""

STORED_HASH_LIMIT = 1 << MAX_HASH_BITS
"""Stored hashes satisfy ``0 <= hash < 2**31`` (docs/06 section 3 CHECK; docs/05 section 7.2)."""

_PRIMARY_RESULT_CODE_MASK = 0xFF
"""An extended SQLite result code keeps its primary code in the low 8 bits (sqlite.org/rescode)."""

_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})

BACKUP_SUFFIX = ".bak-v{version}"
"""Suffix of the copy made before a migration: ``<name>.bak-v<old version>`` (docs/06 section 8)."""

META_CONFIG = "fingerprint_config"
META_CONFIG_ID = "fingerprint_config_id"
META_CREATED_AT = "created_at"
META_CREATED_BY = "created_by_version"

# ------------------------------------------------------------------ SQL
_SONG_COLUMNS = (
    "id, title, artist, file_path, duration_s, content_sha256, n_fingerprints, created_at"
)

LOOKUP_SQL = "SELECT hash, song_id, anchor_frame FROM fingerprints WHERE hash IN ({placeholders})"
"""Hot-path lookup, one statement per chunk of hashes (docs/06 section 4). Test T-DB-12 checks
its query plan uses the covering index."""

LOOKUP_LINEAR_SQL = (
    "SELECT hash, song_id, anchor_frame FROM fingerprints NOT INDEXED "
    "WHERE hash IN ({placeholders})"
)
"""The same lookup forced to scan the table: the benchmark baseline (docs/06 section 4)."""

_INSERT_META = "INSERT INTO meta (key, value) VALUES (?, ?)"
_SELECT_META = "SELECT value FROM meta WHERE key = ?"
_INSERT_SONG = (
    "INSERT INTO songs (title, artist, file_path, duration_s, content_sha256, n_fingerprints, "
    "created_at) VALUES (?, ?, ?, ?, ?, ?, ?)"
)
_INSERT_FINGERPRINT = "INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (?, ?, ?)"
_DELETE_SONG = "DELETE FROM songs WHERE id = ?"
_SELECT_SONG_BY_ID = f"SELECT {_SONG_COLUMNS} FROM songs WHERE id = ?"
_SELECT_SONGS_BY_IDS = f"SELECT {_SONG_COLUMNS} FROM songs WHERE id IN ({{placeholders}})"
_SELECT_SONG_BY_SHA = f"SELECT {_SONG_COLUMNS} FROM songs WHERE content_sha256 = ?"
_SELECT_ALL_SONGS = f"SELECT {_SONG_COLUMNS} FROM songs ORDER BY id"
_SELECT_SAME_TITLE = (
    "SELECT id FROM songs WHERE lower(title) = lower(?) AND lower(artist) = lower(?) ORDER BY id"
)
_SELECT_TOTALS = (
    "SELECT COUNT(*), COALESCE(SUM(n_fingerprints), 0), COALESCE(SUM(duration_s), 0.0) FROM songs"
)
_SELECT_TABLES = "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"
_SELECT_COUNT_MISMATCH = (
    "SELECT s.id FROM songs AS s LEFT JOIN "
    "(SELECT song_id, COUNT(*) AS n FROM fingerprints GROUP BY song_id) AS f ON f.song_id = s.id "
    "WHERE s.n_fingerprints != COALESCE(f.n, 0) ORDER BY s.id"
)
_SELECT_ORPHANS = (
    "SELECT DISTINCT song_id FROM fingerprints "
    "WHERE song_id NOT IN (SELECT id FROM songs) ORDER BY song_id"
)

# ------------------------------------------------------------------ messages
MSG_DB_MISSING = "database {path} does not exist (opened with create=False)"
MSG_NOT_A_LIBRARY = "{path} is not a Sonic Fingerprint library: {reason}"
MSG_NEWER_SCHEMA = (
    "database {path} was created by a newer version (schema {found}; this version reads "
    "schema {supported}); it was not modified"
)
MSG_BACKUP_EXISTS = (
    "cannot migrate {path}: the backup {backup} already exists; move it away and open again"
)
MSG_CONFIG_MISMATCH = (
    "library {path} was built with fingerprint config_id {db_config_id}, but the active "
    "configuration is {active_config_id}; fingerprints from different configurations "
    "cannot be compared"
)
MSG_FINGERPRINT_MISMATCH = (
    "fingerprint has config_id {fingerprint_config_id}, but library {path} was built with "
    "{db_config_id}"
)
MSG_EMPTY_FINGERPRINT = "cannot register a song with an empty fingerprint (0 landmarks)"
MSG_DUPLICATE = "this audio (sha256 {sha256}) is already registered as song id {song_id}"
MSG_SONG_NOT_FOUND = "no song with id {song_id}"
MSG_BUSY = "database {path} is locked by another connection (waited {timeout_ms} ms): {detail}"
MSG_SQLITE = "database {path}: {detail}"
MSG_BAD_HASH_DTYPE = "hashes must be an integer array, got dtype {dtype}"
MSG_BAD_HASH_SHAPE = "hashes must be a 1-D array, got shape {shape}"


# ------------------------------------------------------------------ helpers
def _utc_now() -> str:
    """Return the current time as an ISO-8601 UTC string (docs/06 section 5)."""
    return datetime.now(UTC).strftime(UTC_TIMESTAMP_FORMAT)


def _placeholders(n: int) -> str:
    """Return ``n`` comma-separated ``?`` placeholders."""
    return ",".join("?" * n)


def _song_from_row(row: Sequence[Any]) -> Song:
    """Build a :class:`Song` from a row of ``_SONG_COLUMNS``."""
    song_id, title, artist, file_path, duration_s, sha256, n_fingerprints, created_at = row
    return Song(
        id=int(song_id),
        title=str(title),
        artist=str(artist),
        file_path=None if file_path is None else str(file_path),
        duration_s=float(duration_s),
        content_sha256=str(sha256),
        n_fingerprints=int(n_fingerprints),
        created_at=str(created_at),
    )


def _query_hashes(hashes: npt.ArrayLike) -> list[int]:
    """Return the distinct query hashes that can match a stored row, ascending.

    Args:
        hashes: 1-D integer array of any integer dtype.

    Returns:
        Distinct values in ``[0, STORED_HASH_LIMIT)`` as Python ints; other values can
        never match (docs/06 section 3), so they are dropped before binding.

    Raises:
        TypeError: ``hashes`` is not of an integer dtype.
        ValueError: ``hashes`` is not 1-D.
    """
    array = np.asarray(hashes)
    if not np.issubdtype(array.dtype, np.integer):
        raise TypeError(MSG_BAD_HASH_DTYPE.format(dtype=array.dtype))
    if array.ndim != 1:
        raise ValueError(MSG_BAD_HASH_SHAPE.format(shape=array.shape))
    unique = np.unique(array)
    return [int(h) for h in unique.tolist() if 0 <= h < STORED_HASH_LIMIT]


def _read_only_int64(values: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
    """Return a contiguous read-only ``int64`` copy of ``values``."""
    out = np.ascontiguousarray(values, dtype=np.int64)
    out.setflags(write=False)
    return out


def _hits_from_rows(rows: list[tuple[int, int, int]]) -> HashHits:
    """Sort ``(hash, song_id, anchor_frame)`` rows and return them as :class:`HashHits`."""
    data = np.array(rows, dtype=np.int64).reshape(-1, 3)
    order = np.lexsort((data[:, 2], data[:, 1], data[:, 0]))
    data = data[order]
    return HashHits(
        hashes=_read_only_int64(data[:, 0]),
        song_ids=_read_only_int64(data[:, 1]),
        anchor_frames=_read_only_int64(data[:, 2]),
    )


def _config_id_of_json(text: str) -> str:
    """Return the ``config_id`` of a stored canonical JSON text (docs/03 section 7.2)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:CONFIG_ID_HEX_CHARS]


def _package_version() -> str:
    """Return the installed package version (imported late to avoid an import cycle)."""
    from sonic_fingerprint import __version__

    return __version__


# ------------------------------------------------------------------ repository
class FingerprintRepository:
    """SQLite store of reference songs and their fingerprints (docs/06, docs/07 section 7).

    Implements the ``HashIndex`` and ``SongCatalog`` Protocols. One instance owns one
    connection and must stay on the thread that opened it (docs/06 section 6.4). Create
    instances with :meth:`open`.
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        path: str,
        in_memory: bool,
        config_id: str,
        library: LibraryConfig,
    ) -> None:
        """Wrap an open, migrated, config-checked connection. Use :meth:`open` instead.

        Args:
            conn: The connection, in autocommit mode (``isolation_level=None``).
            path: Database path as given, for messages.
            in_memory: Whether this is a ``:memory:`` database.
            config_id: The library's fingerprint ``config_id``.
            library: Database and registration parameters.
        """
        self._conn = conn
        self._path = path
        self._in_memory = in_memory
        self._config_id = config_id
        self._library = library

    # -------------------------------------------------------------- lifecycle
    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        config: FingerprintConfig,
        library: LibraryConfig,
        *,
        create: bool = True,
    ) -> FingerprintRepository:
        """Open or create a library database (docs/06 sections 3.1, 5, and 8).

        A file is identified before anything is written to it: a file that is not a
        Sonic Fingerprint library, or one written by a newer version, is never modified.

        Args:
            path: Database file, or ``":memory:"`` for a private in-memory database.
            config: Active fingerprint configuration; must match the library's.
            library: Database and registration parameters.
            create: Create a missing file (and its parent folders). Ignored for
                ``":memory:"``, which is always new.

        Returns:
            The open repository.

        Raises:
            SchemaVersionError: The database was created by a newer version.
            ConfigMismatchError: The library was built with a different fingerprint config.
            DatabaseError: The file is missing (``create=False``), is not a library, cannot
                be opened, or a migration failed.
            DatabaseBusyError: Another connection held the write lock for too long.
        """
        text_path = os.fspath(path)
        in_memory = text_path == MEMORY_PATH
        if not in_memory:
            file_path = Path(text_path)
            if not file_path.exists():
                if not create:
                    raise DatabaseError(MSG_DB_MISSING.format(path=text_path))
                try:
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                except OSError as exc:
                    raise DatabaseError(MSG_SQLITE.format(path=text_path, detail=exc)) from exc
        try:
            conn = sqlite3.connect(text_path, isolation_level=None)
        except sqlite3.Error as exc:
            raise _translate(exc, text_path) from exc
        try:
            config_id = _prepare(conn, text_path, in_memory, config, library)
        except BaseException:
            conn.close()
            raise
        return cls(conn, path=text_path, in_memory=in_memory, config_id=config_id, library=library)

    def close(self) -> None:
        """Close the connection. Safe to call more than once."""
        self._conn.close()

    def __enter__(self) -> FingerprintRepository:
        """Return ``self``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the connection."""
        self.close()

    # -------------------------------------------------------------- writes
    def add_song(
        self,
        *,
        title: str,
        artist: str,
        file_path: str | None,
        duration_s: float,
        content_sha256: str,
        fingerprint: Fingerprint,
    ) -> Song:
        """Register a song and its fingerprint in one transaction (docs/06 section 6.1).

        A song with the same title and artist but different audio is allowed and logs a
        warning (docs/06 section 7).

        Args:
            title: Song title; must not be blank.
            artist: Artist name (may be empty).
            file_path: Location of the reference audio, or ``None``.
            duration_s: Duration in seconds; must be positive.
            content_sha256: SHA-256 of the audio file bytes (64 hex characters).
            fingerprint: The song's fingerprint; at least one landmark.

        Returns:
            The stored song.

        Raises:
            ConfigMismatchError: ``fingerprint.config_id`` differs from the library's.
            ValueError: The fingerprint has no landmarks.
            DuplicateSongError: Audio with this SHA-256 is already registered.
            DatabaseError: A constraint rejected the song (e.g. a blank title), or another
                database failure. Nothing is stored.
            DatabaseBusyError: Another connection held the write lock for too long.
        """
        if fingerprint.config_id != self._config_id:
            raise ConfigMismatchError(
                MSG_FINGERPRINT_MISMATCH.format(
                    fingerprint_config_id=fingerprint.config_id,
                    path=self._path,
                    db_config_id=self._config_id,
                ),
                db_config_id=self._config_id,
                active_config_id=fingerprint.config_id,
            )
        n_rows = len(fingerprint)
        if n_rows == 0:
            raise ValueError(MSG_EMPTY_FINGERPRINT)
        created_at = _utc_now()
        song_row = (title, artist, file_path, float(duration_s), content_sha256, n_rows, created_at)
        hashes = fingerprint.hashes.tolist()
        frames = fingerprint.anchor_frames.tolist()
        chunk = self._library.insert_chunk_size
        with self._sqlite_errors():
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                # Read before the INSERT; the warning is logged only after COMMIT, so a
                # rejected duplicate (same SHA-256) never logs it.
                same_title = self._conn.execute(_SELECT_SAME_TITLE, (title, artist)).fetchall()
                song_id = self._conn.execute(_INSERT_SONG, song_row).lastrowid
                for start in range(0, n_rows, chunk):
                    self._conn.executemany(
                        _INSERT_FINGERPRINT,
                        zip(
                            repeat(song_id),
                            hashes[start : start + chunk],
                            frames[start : start + chunk],
                            strict=False,
                        ),
                    )
                self._conn.execute("COMMIT")
            except sqlite3.IntegrityError as exc:
                self._rollback()
                existing = self._duplicate_of(exc, content_sha256)
                if existing is not None:
                    raise DuplicateSongError(
                        MSG_DUPLICATE.format(sha256=content_sha256, song_id=existing.id),
                        existing_song_id=existing.id,
                    ) from exc
                raise
            except BaseException:
                self._rollback()
                raise
        assert song_id is not None  # an INSERT into a rowid table always sets lastrowid
        if same_title:
            logger.warning(
                "%r by %r is also registered with different audio as song id(s) %s; "
                "stored this version as id %d",
                title,
                artist,
                [int(row[0]) for row in same_title],
                song_id,
            )
        logger.info("registered song id=%d %r (%d fingerprints)", song_id, title, n_rows)
        return Song(
            id=song_id,
            title=title,
            artist=artist,
            file_path=file_path,
            duration_s=float(duration_s),
            content_sha256=content_sha256,
            n_fingerprints=n_rows,
            created_at=created_at,
        )

    def remove_song(self, song_id: int) -> None:
        """Remove a song and, by cascade, its fingerprints (docs/06 section 6.2).

        Args:
            song_id: Id of the song to remove.

        Raises:
            SongNotFoundError: No song has this id.
            DatabaseError: Another database failure.
            DatabaseBusyError: Another connection held the write lock for too long.
        """
        song_id = operator.index(song_id)
        with self._sqlite_errors():
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                deleted = self._conn.execute(_DELETE_SONG, (song_id,)).rowcount
                if deleted == 0:
                    raise SongNotFoundError(
                        MSG_SONG_NOT_FOUND.format(song_id=song_id), song_id=song_id
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._rollback()
                raise
        logger.info("removed song id=%d", song_id)

    # -------------------------------------------------------------- reads
    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Return every stored row whose hash is in ``hashes`` (``HashIndex``; docs/06 section 4).

        Args:
            hashes: 1-D array of any integer dtype. Duplicates are ignored, and values that
                no stored hash can have (outside ``[0, 2**31)``) match nothing.

        Returns:
            Read-only ``int64`` arrays sorted by ``(hash, song_id, anchor_frame)``.

        Raises:
            TypeError: ``hashes`` is not of an integer dtype.
            ValueError: ``hashes`` is not 1-D.
            DatabaseError: The query failed.
        """
        return self._lookup(hashes, LOOKUP_SQL)

    def lookup_linear(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Same as :meth:`lookup`, but forced to scan the table (benchmark baseline).

        Args:
            hashes: As for :meth:`lookup`.

        Returns:
            Exactly what :meth:`lookup` returns.

        Raises:
            TypeError: ``hashes`` is not of an integer dtype.
            ValueError: ``hashes`` is not 1-D.
            DatabaseError: The query failed.
        """
        return self._lookup(hashes, LOOKUP_LINEAR_SQL)

    def get_songs(self, song_ids: Sequence[int]) -> dict[int, Song]:
        """Return the songs with the given ids (``SongCatalog``); missing ids are absent.

        Args:
            song_ids: Song ids; duplicates are ignored.

        Returns:
            Mapping of id to song.

        Raises:
            DatabaseError: The query failed.
        """
        wanted = sorted({operator.index(i) for i in song_ids})
        chunk = self._library.lookup_chunk_size
        songs: dict[int, Song] = {}
        with self._sqlite_errors():
            for start in range(0, len(wanted), chunk):
                part = wanted[start : start + chunk]
                sql = _SELECT_SONGS_BY_IDS.format(placeholders=_placeholders(len(part)))
                for row in self._conn.execute(sql, part):
                    song = _song_from_row(row)
                    songs[song.id] = song
        return songs

    def get_song(self, song_id: int) -> Song:
        """Return one song.

        Args:
            song_id: Song id.

        Returns:
            The song.

        Raises:
            SongNotFoundError: No song has this id.
            DatabaseError: The query failed.
        """
        song_id = operator.index(song_id)
        with self._sqlite_errors():
            row = self._conn.execute(_SELECT_SONG_BY_ID, (song_id,)).fetchone()
        if row is None:
            raise SongNotFoundError(MSG_SONG_NOT_FOUND.format(song_id=song_id), song_id=song_id)
        return _song_from_row(row)

    def find_by_sha256(self, content_sha256: str) -> Song | None:
        """Return the song whose audio has this SHA-256, or ``None`` (docs/06 section 7).

        Args:
            content_sha256: SHA-256 of the audio file bytes.

        Returns:
            The song, or ``None``.

        Raises:
            DatabaseError: The query failed.
        """
        with self._sqlite_errors():
            row = self._conn.execute(_SELECT_SONG_BY_SHA, (content_sha256,)).fetchone()
        return None if row is None else _song_from_row(row)

    def list_songs(self) -> list[Song]:
        """Return every song, ordered by id.

        Raises:
            DatabaseError: The query failed.
        """
        with self._sqlite_errors():
            return [_song_from_row(row) for row in self._conn.execute(_SELECT_ALL_SONGS)]

    def stats(self) -> LibraryStats:
        """Summarise the library.

        ``db_size_bytes`` is ``page_count * page_size``: the logical size of the database,
        including pages still in the write-ahead log; ``None`` for ``:memory:``.

        Raises:
            DatabaseError: The query failed.
        """
        with self._sqlite_errors():
            n_songs, n_fingerprints, total_duration = self._conn.execute(_SELECT_TOTALS).fetchone()
            size = None
            if not self._in_memory:
                page_count = self._pragma_int("page_count")
                size = page_count * self._pragma_int("page_size")
            version = self._pragma_int("user_version")
        return LibraryStats(
            n_songs=int(n_songs),
            n_fingerprints=int(n_fingerprints),
            total_duration_s=float(total_duration),
            db_size_bytes=size,
            schema_version=version,
            config_id=self._config_id,
        )

    def verify_integrity(self) -> IntegrityReport:
        """Run the integrity checks of docs/06 section 10. Nothing is repaired.

        Returns:
            Every check, in order, with what it found.

        Raises:
            DatabaseError: A check could not run.
        """
        with self._sqlite_errors():
            checks = (
                self._check_sqlite_integrity(),
                self._check_foreign_keys(),
                self._check_counts(),
                self._check_orphans(),
                self._check_config_id(),
                self._check_schema_version(),
            )
        return IntegrityReport(ok=all(c.passed for c in checks), checks=checks)

    # -------------------------------------------------------------- internals
    def _lookup(self, hashes: npt.NDArray[np.int64], template: str) -> HashHits:
        """Run a lookup statement per chunk of query hashes and sort the rows."""
        query = _query_hashes(hashes)
        chunk = self._library.lookup_chunk_size
        rows: list[tuple[int, int, int]] = []
        with self._sqlite_errors():
            for start in range(0, len(query), chunk):
                part = query[start : start + chunk]
                sql = template.format(placeholders=_placeholders(len(part)))
                rows.extend(self._conn.execute(sql, part))
        return _hits_from_rows(rows)

    def _duplicate_of(self, exc: sqlite3.IntegrityError, content_sha256: str) -> Song | None:
        """Return the stored song if ``exc`` is a UNIQUE violation on this SHA-256."""
        if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
            return None
        return self.find_by_sha256(content_sha256)

    def _rollback(self) -> None:
        """Roll back the open transaction, if any."""
        if self._conn.in_transaction:
            self._conn.execute("ROLLBACK")

    @contextmanager
    def _sqlite_errors(self) -> Iterator[None]:
        """Translate ``sqlite3`` errors raised inside the block into ``DatabaseError``."""
        try:
            yield
        except sqlite3.Error as exc:
            raise _translate(exc, self._path) from exc

    def _pragma_int(self, name: str) -> int:
        """Return an integer-valued pragma."""
        return int(self._conn.execute(f"PRAGMA {name}").fetchone()[0])

    def _check_sqlite_integrity(self) -> IntegrityCheck:
        """Check 1: ``PRAGMA integrity_check`` returns ``ok``."""
        messages = [str(row[0]) for row in self._conn.execute("PRAGMA integrity_check")]
        passed = messages == ["ok"]
        return IntegrityCheck("integrity_check", passed, "; ".join(messages))

    def _check_foreign_keys(self) -> IntegrityCheck:
        """Check 2: ``PRAGMA foreign_key_check`` is empty."""
        rows = self._conn.execute("PRAGMA foreign_key_check").fetchall()
        if not rows:
            return IntegrityCheck("foreign_key_check", True, "no violations")
        tables = sorted({str(row[0]) for row in rows})
        detail = f"{len(rows)} rows violate a foreign key in {', '.join(tables)}"
        return IntegrityCheck("foreign_key_check", False, detail)

    def _check_counts(self) -> IntegrityCheck:
        """Check 3: every song's ``n_fingerprints`` equals its stored row count."""
        bad = [int(row[0]) for row in self._conn.execute(_SELECT_COUNT_MISMATCH)]
        if not bad:
            return IntegrityCheck("n_fingerprints", True, "every song's count matches its rows")
        return IntegrityCheck("n_fingerprints", False, f"count differs for song ids {bad}")

    def _check_orphans(self) -> IntegrityCheck:
        """Check 4: no fingerprint row points at a missing song."""
        orphans = [int(row[0]) for row in self._conn.execute(_SELECT_ORPHANS)]
        if not orphans:
            return IntegrityCheck("orphan_fingerprints", True, "no orphan rows")
        return IntegrityCheck(
            "orphan_fingerprints", False, f"rows refer to missing song ids {orphans}"
        )

    def _check_config_id(self) -> IntegrityCheck:
        """Check 5: the stored ``config_id`` is the id of the stored configuration JSON."""
        stored_json = _meta(self._conn, META_CONFIG)
        stored_id = _meta(self._conn, META_CONFIG_ID)
        if stored_json is None or stored_id is None:
            return IntegrityCheck("config_id", False, "meta rows for the configuration are missing")
        computed = _config_id_of_json(stored_json)
        if computed != stored_id:
            detail = (
                f"stored config_id {stored_id} but the stored configuration hashes to {computed}"
            )
            return IntegrityCheck("config_id", False, detail)
        return IntegrityCheck("config_id", True, f"config_id {stored_id}")

    def _check_schema_version(self) -> IntegrityCheck:
        """Check 6: ``user_version`` equals the schema version this code reads."""
        version = self._pragma_int("user_version")
        passed = version == schema.SCHEMA_VERSION
        detail = f"user_version {version}, expected {schema.SCHEMA_VERSION}"
        return IntegrityCheck("schema_version", passed, detail)


class LinearScanIndex:
    """A ``HashIndex`` that scans the whole table: the indexed lookup's benchmark baseline.

    Wraps a repository and answers :meth:`lookup` with
    :meth:`FingerprintRepository.lookup_linear` (docs/06 section 4; EV-08).
    """

    def __init__(self, repository: FingerprintRepository) -> None:
        """Wrap ``repository``.

        Args:
            repository: The repository to scan.
        """
        self._repository = repository

    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Return every stored row whose hash is in ``hashes``, by scanning the table.

        Args:
            hashes: As for :meth:`FingerprintRepository.lookup`.

        Returns:
            Exactly what :meth:`FingerprintRepository.lookup` returns.
        """
        return self._repository.lookup_linear(hashes)


# ------------------------------------------------------------------ opening
def _translate(exc: sqlite3.Error, path: str) -> DatabaseError:
    """Map a ``sqlite3`` error to ``DatabaseBusyError`` or ``DatabaseError``."""
    code = getattr(exc, "sqlite_errorcode", None)
    if code is not None and code & _PRIMARY_RESULT_CODE_MASK in _BUSY_CODES:
        return DatabaseBusyError(MSG_BUSY.format(path=path, timeout_ms=BUSY_TIMEOUT_MS, detail=exc))
    return DatabaseError(MSG_SQLITE.format(path=path, detail=exc))


def _meta(conn: sqlite3.Connection, key: str) -> str | None:
    """Return a ``meta`` value, or ``None`` if the key is absent."""
    row = conn.execute(_SELECT_META, (key,)).fetchone()
    return None if row is None else str(row[0])


def _prepare(
    conn: sqlite3.Connection,
    path: str,
    in_memory: bool,
    config: FingerprintConfig,
    library: LibraryConfig,
) -> str:
    """Identify, configure, migrate, and config-check a fresh connection.

    The steps follow docs/06 section 8; nothing is written until the file is known to be
    empty or an older-or-equal library.

    Returns:
        The library's fingerprint ``config_id``.
    """
    try:
        conn.execute(f"PRAGMA busy_timeout = {int(BUSY_TIMEOUT_MS)}")
        conn.execute("PRAGMA foreign_keys = ON")
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        tables = [str(row[0]) for row in conn.execute(_SELECT_TABLES)]
    except sqlite3.Error as exc:  # e.g. "file is not a database"
        translated = _translate(exc, path)
        if isinstance(translated, DatabaseBusyError):
            raise translated from exc
        raise DatabaseError(MSG_NOT_A_LIBRARY.format(path=path, reason=exc)) from exc
    try:
        if version == 0 and tables:
            reason = f"it has tables {tables} but no schema version"
            raise DatabaseError(MSG_NOT_A_LIBRARY.format(path=path, reason=reason))
        if version > schema.SCHEMA_VERSION:
            raise SchemaVersionError(
                MSG_NEWER_SCHEMA.format(path=path, found=version, supported=schema.SCHEMA_VERSION)
            )
        if version > 0 and "meta" not in tables:
            reason = f"schema version {version} but no meta table"
            raise DatabaseError(MSG_NOT_A_LIBRARY.format(path=path, reason=reason))
        if not in_memory:
            mode = str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0])
            if mode.lower() != "wal":
                logger.warning("database %s: journal mode is %s, not WAL", path, mode)
        conn.execute("PRAGMA synchronous = NORMAL")
        if version == 0:
            _create(conn, path, config)
        elif version < schema.SCHEMA_VERSION:
            _upgrade(conn, path, in_memory, version, library)
        stored_id = _meta(conn, META_CONFIG_ID)
    except sqlite3.Error as exc:
        raise _translate(exc, path) from exc
    if stored_id is None:
        reason = f"meta has no {META_CONFIG_ID}"
        raise DatabaseError(MSG_NOT_A_LIBRARY.format(path=path, reason=reason))
    if stored_id != config.config_id:
        raise ConfigMismatchError(
            MSG_CONFIG_MISMATCH.format(
                path=path, db_config_id=stored_id, active_config_id=config.config_id
            ),
            db_config_id=stored_id,
            active_config_id=config.config_id,
        )
    return stored_id


def _apply(
    conn: sqlite3.Connection,
    migrations: Sequence[schema.Migration],
    meta_rows: Sequence[tuple[str, str]] = (),
) -> None:
    """Apply migrations and optional ``meta`` rows in one transaction, then set the version.

    ``user_version`` is set last, inside the transaction, so a failed script never
    advances it (docs/06 section 8).
    """
    script = "BEGIN IMMEDIATE;\n" + "\n".join(m.sql for m in migrations)
    try:
        conn.executescript(script)
        conn.executemany(_INSERT_META, meta_rows)
        conn.execute(f"PRAGMA user_version = {int(migrations[-1].version)}")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _create(conn: sqlite3.Connection, path: str, config: FingerprintConfig) -> None:
    """Create a library: every migration plus the ``meta`` rows, in one transaction."""
    meta_rows = (
        (META_CONFIG, config.canonical_json()),
        (META_CONFIG_ID, config.config_id),
        (META_CREATED_AT, _utc_now()),
        (META_CREATED_BY, _package_version()),
    )
    _apply(conn, schema.load_migrations(), meta_rows)
    logger.info(
        "created library %s (schema %d, config_id %s)",
        path,
        schema.SCHEMA_VERSION,
        config.config_id,
    )


def _upgrade(
    conn: sqlite3.Connection, path: str, in_memory: bool, version: int, library: LibraryConfig
) -> None:
    """Back up an older library, then apply each missing migration in its own transaction."""
    if not in_memory and library.backup_before_migrate:
        backup = Path(path).with_name(Path(path).name + BACKUP_SUFFIX.format(version=version))
        if backup.exists():
            raise DatabaseError(MSG_BACKUP_EXISTS.format(path=path, backup=backup))
        target = sqlite3.connect(backup)
        try:
            conn.backup(target)
        finally:
            target.close()
        logger.info("backed up %s to %s before migrating", path, backup)
    for migration in schema.load_migrations():
        if migration.version > version:
            _apply(conn, (migration,))
            logger.info("migrated %s to schema %d (%s)", path, migration.version, migration.name)
