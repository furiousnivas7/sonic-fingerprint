-- Schema version 1 (docs/06 section 3).
-- The migration runner wraps this script in one transaction and sets PRAGMA user_version
-- after it succeeds (docs/06 section 8). Do not add BEGIN, COMMIT, or PRAGMA user_version here.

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
