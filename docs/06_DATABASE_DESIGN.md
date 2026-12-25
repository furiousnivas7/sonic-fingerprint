# 06 — Database Design

| | |
|---|---|
| **Document ID** | SF-06 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2026-12-25 |
| **Depends on** | [03](03_TECHNICAL_SPECIFICATION.md), [05](05_FINGERPRINT_ALGORITHM.md) §7–§9 |
| **Defines** | SQLite schema, indexes, constraints, transactions, duplicate handling, migrations, integrity checks |
| **Delivered in** | Phase 07 (schema v1), Phase 11 (schema v2: recognition log) |

---

## 1. Purpose and design goals

The database stores *reference* songs and the fingerprints of those songs, and answers one question quickly: **"which `(song, frame)` rows have this hash?"**

| Goal | Consequence |
|---|---|
| Fast lookup by hash | Covering index on `hash` (§4) |
| Persistence across restarts | File-backed SQLite, WAL mode |
| All-or-nothing registration | One transaction per song (§6) |
| No silent corruption | Foreign keys, CHECK constraints, integrity check (§10), config guard (§3.1) |
| Evolvable | `PRAGMA user_version` + ordered migration scripts (§8) |
| Testable | The matcher sees only the `HashIndex` Protocol; the repository is one implementation |

SQLite is chosen because it is in the standard library, needs no server, and handles the Level 2 scale (§9). (ADR-008.)

## 2. Logical model

```
 ┌──────────────┐ 1                      n ┌──────────────────────────┐
 │    songs     │──────────────────────────│       fingerprints       │
 │──────────────│  songs.id ◄── song_id    │──────────────────────────│
 │ id        PK │       ON DELETE CASCADE  │ id            PK         │
 │ title        │                          │ song_id       FK → songs │
 │ artist       │                          │ hash                     │
 │ file_path    │                          │ anchor_frame             │
 │ duration_s   │                          └──────────────────────────┘
 │ content_sha256 UNIQUE
 │ n_fingerprints│        ┌──────────────────────┐
 │ created_at   │ 1     n │  recognition_log (v2)│  song_id → songs.id  ON DELETE SET NULL
 └──────────────┘─────────│ id, queried_at, ...  │
                          └──────────────────────┘
 ┌──────────────┐
 │     meta     │   key/value: fingerprint_config (JSON), fingerprint_config_id, created_at, ...
 └──────────────┘
```

Deviations from the project blueprint's suggested columns (all deliberate, recorded in ADR-008):

| Blueprint | Here | Why |
|---|---|---|
| `songs.duration` | `songs.duration_s` | Unit in the name. |
| `fingerprints.anchor_time` | `fingerprints.anchor_frame` (integer) | Time is an integer frame index everywhere ([05](05_FINGERPRINT_ALGORITHM.md) §1); integers are exact for offset arithmetic. Seconds = `anchor_frame · hop_length / sample_rate`. |
| — | `songs.content_sha256`, `songs.n_fingerprints`, `songs.created_at` | Duplicate detection; cheap statistics and integrity checks; provenance. |
| — | `meta` table | Stores the fingerprint configuration the library was built with. |

## 3. Table definitions — schema version 1

```sql
-- migrations/001_initial.sql
CREATE TABLE meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE songs (
    id              INTEGER PRIMARY KEY,
    title           TEXT    NOT NULL CHECK (length(trim(title)) > 0),
    artist          TEXT    NOT NULL DEFAULT '',
    file_path       TEXT,
    duration_s      REAL    NOT NULL CHECK (duration_s > 0),
    content_sha256  TEXT    NOT NULL UNIQUE CHECK (length(content_sha256) = 64),
    n_fingerprints  INTEGER NOT NULL CHECK (n_fingerprints > 0),
    created_at      TEXT    NOT NULL                       -- ISO-8601 UTC, e.g. 2026-12-23T16:41:00Z
);

CREATE TABLE fingerprints (
    id            INTEGER PRIMARY KEY,
    song_id       INTEGER NOT NULL REFERENCES songs(id) ON DELETE CASCADE,
    hash          INTEGER NOT NULL CHECK (hash >= 0 AND hash < 2147483648),
    anchor_frame  INTEGER NOT NULL CHECK (anchor_frame >= 0)
);

-- Lookup path: covering index, so a hash query is answered from the index alone.
CREATE INDEX idx_fingerprints_hash_cover ON fingerprints (hash, song_id, anchor_frame);
-- Needed for ON DELETE CASCADE and per-song counts (otherwise each song delete scans the table).
CREATE INDEX idx_fingerprints_song ON fingerprints (song_id);
```

The script contains no `PRAGMA user_version`, `BEGIN`, or `COMMIT`. The migration runner (§8) wraps it in one transaction and sets `user_version = 1` as the last statement of that transaction, so a failed migration never advances the version. The file ships as package data (`src/sonic_fingerprint/database/migrations/001_initial.sql`).

*Design-time check.* The DDL above (and the v2 DDL in §8) was executed against SQLite 3.55.0. Confirmed: the lookup plan is `SEARCH fingerprints USING COVERING INDEX idx_fingerprints_hash_cover (hash=?)`; with `NOT INDEXED` it is `SCAN fingerprints`; the CHECK, UNIQUE, and foreign-key constraints reject bad rows; `ON DELETE CASCADE` removes a song's fingerprints. This verifies the schema's *syntax and behaviour*, not its performance (§9 is still an estimate).

### 3.1 The `meta` table and the configuration guard

At creation the repository writes:

| key | value |
|---|---|
| `fingerprint_config` | canonical JSON of the `FingerprintConfig` used |
| `fingerprint_config_id` | its `config_id` |
| `created_at` | ISO-8601 UTC |
| `created_by_version` | `sonic_fingerprint.__version__` |

On every open, the repository compares `fingerprint_config_id` with the active configuration's. **A mismatch raises `ConfigMismatchError`** naming both ids: fingerprints produced under different parameters are not comparable, so matching would silently return garbage. (ADR-013.)

### 3.2 Why `n_fingerprints` is stored

It makes `stats()` and the integrity check `O(songs)` instead of `O(rows)`. It is set in the same transaction that inserts the rows, and verified by §10.

## 4. Indexing — why the hash must be indexed

**Query shape on the hot path:**

```sql
SELECT hash, song_id, anchor_frame
FROM   fingerprints
WHERE  hash IN (?, ?, …)          -- up to lookup_chunk_size = 900 values per statement
```

| Strategy | Cost per query hash | Cost per query (≈ 400 distinct hashes, `R` rows) |
|---|---|---|
| **No index** (linear scan) | scan all `R` rows | `O(R)` — each statement reads the whole table (≈ 8 M rows for 500 songs) |
| **B-tree index on `hash`** | `O(log R + postings)` | `O(|U| · (log R + postings))` — independent of how many songs exist apart from the `log R` term |

The index turns "compare against every fingerprint in the library" into "go straight to the rows that share this hash". Benchmark EV-08 / EXP-09 measures the gap and proves both strategies return identical rows.

**Why a *covering* index `(hash, song_id, anchor_frame)`.** The query needs exactly those three columns. With a covering index SQLite answers from the index B-tree alone and never visits the table rows, roughly halving the pages read. Cost: a larger index (§9). Test `T-DB-12` asserts via `EXPLAIN QUERY PLAN` that the lookup reports `USING COVERING INDEX idx_fingerprints_hash_cover`.

**The linear-scan baseline** uses SQLite's `NOT INDEXED` clause (`… FROM fingerprints NOT INDEXED WHERE hash IN (…)`) to force a table scan on the same data, so the comparison is like-for-like.

**Alternative recorded, not adopted:** `WITHOUT ROWID` with primary key `(hash, song_id, anchor_frame)` removes the separate index and `id` column and roughly halves storage. It was deferred because it would drop the blueprint's `id` column and make the `NOT INDEXED` baseline impossible to express on the same table; it is revisited in Phase 12 (OD-03).

## 5. Data types and constraints

| Column | SQLite type | Python ↔ SQLite | Constraint rationale |
|---|---|---|---|
| `songs.id`, `fingerprints.id` | `INTEGER PRIMARY KEY` (rowid alias) | `int` | Auto-assigned. Without `AUTOINCREMENT`, SQLite may reuse the highest id after that row is deleted, so ids are unique among *current* rows only; nothing outside the database (including `recognition_log`, which uses `ON DELETE SET NULL`) may treat an id as a permanent identity. |
| `title` | `TEXT` | `str` | Non-blank. |
| `artist` | `TEXT` | `str` | May be empty string, never NULL. |
| `file_path` | `TEXT` NULL | `str \| None` | Provenance only; the engine never reads the file again. `None` for in-memory sources. |
| `duration_s` | `REAL` | `float` | `> 0`. |
| `content_sha256` | `TEXT` | 64-char lowercase hex | `UNIQUE`; duplicate detection (§7). |
| `n_fingerprints` | `INTEGER` | `int` | `> 0`. |
| `created_at` | `TEXT` | ISO-8601 UTC `YYYY-MM-DDTHH:MM:SSZ` | Sortable as text. |
| `fingerprints.hash` | `INTEGER` | `int` (from `uint32`) | `0 ≤ hash < 2^31` matches [05](05_FINGERPRINT_ALGORITHM.md) §7.2. Python ints are passed explicitly (`int(x)`), never NumPy scalars. |
| `anchor_frame` | `INTEGER` | `int` (from `int32`) | `≥ 0`. |

Connection settings, applied on every connection, in this order. The first two affect only the connection and are set at once. The last two are set only after the file has been identified as an empty database or a library (§8), because switching to WAL rewrites the file header and a file that is not a library must never be modified.

```sql
PRAGMA busy_timeout = 5000;         -- ms to wait for a lock (BUSY_TIMEOUT_MS in database.repository)
PRAGMA foreign_keys = ON;           -- off by default in SQLite; MUST be set per connection
-- identify the file (§8), then:
PRAGMA journal_mode = WAL;          -- file databases only; readers do not block the writer
PRAGMA synchronous = NORMAL;        -- safe with WAL (a power loss may drop the last transaction, never corrupt)
```

If `journal_mode = WAL` does not take effect (a file system without the shared memory WAL needs), the repository logs a `WARNING` and continues in the mode SQLite reports; readers may then wait for writers.

`sqlite3.connect(path, isolation_level=None)` (autocommit mode) with **explicit** `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK`, so transaction boundaries are visible in the code and not dependent on Python's implicit behaviour.

## 6. Transactions

### 6.1 Registering a song

```python
# all heavy work (decode, fingerprint) happens BEFORE the transaction opens
conn.execute("BEGIN IMMEDIATE")                       # takes the write lock now; short critical section
try:
    cur = conn.execute("INSERT INTO songs (title, artist, file_path, duration_s, content_sha256,
                         n_fingerprints, created_at) VALUES (?,?,?,?,?,?,?)", (...))
    song_id = cur.lastrowid
    for chunk in chunks(zip(hashes, frames), insert_chunk_size):          # 50 000 rows
        conn.executemany("INSERT INTO fingerprints (song_id, hash, anchor_frame) VALUES (?,?,?)",
                         ((song_id, int(h), int(f)) for h, f in chunk))
    conn.execute("COMMIT")
except BaseException:
    conn.execute("ROLLBACK")
    raise
```

Property: after any failure (including `KeyboardInterrupt` or an injected exception in the middle of the inserts) the database contains **no trace** of the song (`T-DB-08`).

`UNIQUE(content_sha256)` violation → `sqlite3.IntegrityError` → translated to `DuplicateSongError` (the transaction rolls back). Other constraint failures (blank title, `duration_s ≤ 0`, a SHA-256 that is not 64 characters) roll back and raise `DatabaseError`. A fingerprint with no landmarks is a programming error and raises `ValueError` before the transaction opens; the user-facing minimum (`min_reference_landmarks`, `InsufficientLandmarksError`) is checked by `Recognizer` (02 §3.1).

The same-title query of §7 runs inside the transaction, before the `INSERT`; its `WARNING` is logged only after `COMMIT`, so a rejected registration never logs it.

### 6.2 Removing a song

```python
conn.execute("BEGIN IMMEDIATE")
conn.execute("DELETE FROM songs WHERE id = ?", (song_id,))      # cascades to fingerprints via idx_fingerprints_song
conn.execute("COMMIT")
```

Deleting ~100 000 rows is a normal operation (~tens of ms to seconds); no special handling.

### 6.3 Reads

Lookups run outside explicit transactions. In WAL mode a reader sees a consistent snapshot and is never blocked by a concurrent registration.

### 6.4 Concurrency

One connection per `FingerprintRepository` instance; instances are not shared across threads (`check_same_thread=True`). Multiple processes may open the same file: many readers, one writer at a time (`busy_timeout` then `DatabaseBusyError`).

## 7. Duplicate detection

| Case | Detected by | Behaviour |
|---|---|---|
| Same file registered again (identical bytes) | `content_sha256` (SHA-256 of the file bytes, computed by the loader) | `on_duplicate="error"` (default): `DuplicateSongError(existing_song_id)`; `"skip"`: return the existing `Song` unchanged. The repository always raises `DuplicateSongError`; `Recognizer.register_song` applies `on_duplicate` by calling `find_by_sha256` first ([02](02_SYSTEM_ARCHITECTURE.md) §3.1; Phase 08). |
| Same title and artist, different audio | `SELECT … WHERE lower(title)=lower(?) AND lower(artist)=lower(?)` (SQLite's `lower()` folds ASCII letters only) | **Allowed** (live vs studio versions are legitimately different); logs a `WARNING` naming the existing ids. |
| Same song, re-encoded copy (different bytes) | — not detected by hash | Documented limitation. A fingerprint self-match check (register-time near-duplicate detection) is a Level 3 item (OD-05). |

## 8. Migrations

- **Version** = `PRAGMA user_version` (integer). The code declares `SCHEMA_VERSION` (1 in Phase 07, 2 after Phase 11).
- **Scripts**: `src/sonic_fingerprint/database/migrations/NNN_description.sql`, shipped as package data and applied in order. Each script is DDL only (no `BEGIN`, `COMMIT`, or `PRAGMA user_version`) and is idempotent *as a unit*: the runner executes it inside one transaction and sets `user_version = NNN` as the last statement of that transaction. `database.schema.load_migrations` finds the scripts and checks that they are named `NNN_description.sql`, numbered exactly `1…N` with `N = SCHEMA_VERSION`, and that each ends with a complete SQL statement; a broken set raises `DatabaseError`.
- **On open** (`FingerprintRepository.open`):
  1. a missing file is created, with its parent folders, unless `create=False`, which raises `DatabaseError`; `":memory:"` is always a new database;
  2. **identify before writing:** read `user_version` and the table list. Not an SQLite file, tables but `user_version = 0`, or `user_version > 0` without a `meta` table → `DatabaseError` ("not a Sonic Fingerprint library"); the file is not modified. A lock held by another connection here raises `DatabaseBusyError`;
  3. `user_version > SCHEMA_VERSION` → `SchemaVersionError` ("database was created by a newer version"); never modify it;
  4. empty (`user_version = 0` and no tables) → apply all migrations, write the `meta` rows, and set `user_version`, all in **one** transaction, so a failed creation leaves an empty file;
  5. `user_version < SCHEMA_VERSION` → (file databases) copy the database to `<name>.bak-v<old>` with SQLite's online backup API unless `LibraryConfig.backup_before_migrate` is false, then apply each missing script in its own transaction; log at INFO. If the backup file already exists, raise `DatabaseError` and change nothing: an earlier backup is never overwritten;
  6. `user_version == SCHEMA_VERSION` → proceed;
  7. the configuration guard of §3.1: a missing `fingerprint_config_id` row → `DatabaseError`; a different id → `ConfigMismatchError`.
- **Forward-only.** No down-migrations; the backup is the rollback.
- **Phase 11 migration (`002_recognition_log.sql`):**

```sql
CREATE TABLE recognition_log (
    id                INTEGER PRIMARY KEY,
    queried_at        TEXT    NOT NULL,                       -- ISO-8601 UTC
    query_label       TEXT,                                   -- file NAME only, never a path
    query_duration_s  REAL    NOT NULL,
    status            TEXT    NOT NULL CHECK (status IN ('STRONG_MATCH','WEAK_MATCH','NO_MATCH')),
    song_id           INTEGER REFERENCES songs(id) ON DELETE SET NULL,
    votes             INTEGER,
    runner_up_votes   INTEGER,
    n_query_landmarks INTEGER NOT NULL,
    latency_ms        REAL    NOT NULL
);
CREATE INDEX idx_recognition_log_time ON recognition_log (queried_at);
```

  (`LibraryConfig.backup_before_migrate` already exists from Phase 01, default `True`.)
- A migration test (`T-DB-15`) builds a v1 database with data, opens it with the v2 code, and asserts the data is intact and the new table exists.

## 9. Size and performance estimates

**All figures are design-time estimates. Phase 10 and Phase 12 replace them with measurements.**

Inputs: ≈ 84 landmarks per second of audio (synthetic prototype, [05](05_FINGERPRINT_ALGORITHM.md) Appendix A — to be re-measured on real music).

*Phase 06 measurement (synthetic, `make_song`):* 42.8 landmarks/s ([05](05_FINGERPRINT_ALGORITHM.md) §6.2 notes), which would halve the rows and sizes below (500 songs × 200 s ≈ 4.3 M rows, ≈ 240 MB). The table keeps the design estimate until Phase 10 measures real music, whose density may differ in either direction.

*Phase 07 measurement (synthetic, `make_song`, `experiments/db_lookup_report.py`, Apple-silicon laptop, SQLite 3.55.0):* a 100-song × 40 s library has 169 826 rows in 8.1 MB, **48 B per row** (table and both indexes), below the 55 B estimate. `add_song` inserted 189 000 rows/s. For twenty 5 s excerpts (median 224 distinct hashes, 408 rows returned), the indexed lookup took a median 0.36 ms and the `NOT INDEXED` scan 15.7 ms, returning identical rows. Removing one song (1 703 rows) took 7.7 ms. These are synthetic, single-machine figures, not evidence about real music; EV-08 / EXP-09 measure them in Phase 10.

| Library | Rows | Table + 2 indexes (≈ 55 B/row, rough) |
|---|---|---|
| 100 songs × 200 s | ≈ 1.7 M | ≈ 90 MB |
| 500 songs × 200 s | ≈ 8.4 M | ≈ 460 MB |
| 1 000 songs × 200 s | ≈ 16.8 M | ≈ 0.9 GB |

Each byte-per-row figure is an order-of-magnitude guess: a rowid-table row with four small integers is ~15–20 B, the covering index entry ~12–15 B, the song index ~8–10 B, plus B-tree overhead. Measure with `dbstat` or file size after building a real library.

Other expectations:

- **Bulk insert:** `executemany` in 50 000-row chunks inside one transaction; expected hundreds of thousands of rows per second.
- **Lookup:** a 5 s query has ≈ 400 distinct hashes → one `IN` statement (≤ 900 values); expected single- to low-double-digit milliseconds with a warm cache.
- **Chunking:** SQLite's host-parameter limit is 999 in older builds and 32 766 in current ones; 900 is safe for both.
- **Hash-space occupancy:** the prototype showed 14 % of hashes occurring in ≥ 2 songs at only 100 short songs (37.6 % with Phase 06's `make_song`, whose notes sit on a semitone grid; [05](05_FINGERPRINT_ALGORITHM.md) §7.4); expect posting lists to lengthen as the library grows. This is the main driver of lookup cost and of false hits. If it hurts, options (Level 3, OD-04): stop-list over-popular hashes; make `fan_out` smaller; coarser quantisation.

## 10. Integrity checks

`FingerprintRepository.verify_integrity() -> IntegrityReport` (CLI: `sonic-fingerprint verify`; FR-22) runs, in order:

1. `PRAGMA integrity_check` → must return `ok` (SQLite's check also re-verifies `NOT NULL` and `CHECK` constraints).
2. `PRAGMA foreign_key_check` → must be empty.
3. For every song: `n_fingerprints == COUNT(*) FROM fingerprints WHERE song_id = ?` (single grouped query).
4. No `fingerprints` row whose `song_id` has no song (belt and braces).
5. `meta.fingerprint_config_id` equals the id of the stored `fingerprint_config` JSON.
6. `user_version == SCHEMA_VERSION`.

The report lists each check with pass/fail and offending ids, under the names `integrity_check`, `foreign_key_check`, `n_fingerprints`, `orphan_fingerprints`, `config_id`, and `schema_version`. Nothing is repaired automatically.

## 11. Repository operations (summary of SQL)

Method signatures are in [07](07_API_AND_MODULE_CONTRACTS.md) §7.

| Operation | SQL (parameters bound) |
|---|---|
| `find_by_sha256` | `SELECT … FROM songs WHERE content_sha256 = ?` |
| `add_song` | §6.1 |
| `remove_song` | §6.2 |
| `get_songs(ids)` | `SELECT … FROM songs WHERE id IN (…)` (chunked by `lookup_chunk_size`) |
| `list_songs` | `SELECT … FROM songs ORDER BY id` |
| `lookup(hashes)` | `SELECT hash, song_id, anchor_frame FROM fingerprints WHERE hash IN (…)` per chunk of distinct query hashes (values outside `[0, 2^31)` are dropped first: no stored row can have them); results concatenated and **sorted by `hash`** (then `song_id`, `anchor_frame`) in NumPy |
| `lookup_linear(hashes)` | same with `NOT INDEXED` (benchmark only) |
| `stats` | `SELECT COUNT(*), SUM(n_fingerprints), SUM(duration_s) FROM songs`; `db_size_bytes = page_count × page_size` (the logical size, including pages still in the WAL; `None` for `:memory:`) |
| `posting_stats` (evaluation) | `SELECT COUNT(*), COUNT(DISTINCT hash) …` and a histogram query — an optional SQL form, for large libraries, of the array function `evaluation.metrics.posting_stats` ([07](07_API_AND_MODULE_CONTRACTS.md) §4.7) |
| `append_recognition_log` (v2) | `INSERT INTO recognition_log …` |
