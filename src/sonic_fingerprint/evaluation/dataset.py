"""Manifest loading, track split, and query generation (docs/08 section 6; docs/07 section 4.9).

The evaluation dataset is described by a committed CSV manifest; the audio itself lives
outside the repository, under a data folder given on the command line (docs/08 section 6.7).
Nothing here touches the network: tracks are fetched by a script in ``experiments/``.

Splits and queries are seeded, so the same manifest and seed always give the same pools,
roles and excerpts (docs/05 section 13; docs/08 sections 6.4-6.5).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

import numpy as np
import numpy.typing as npt

Pool = Literal["dev", "test"]
Role = Literal["library", "unknown"]
POOLS: tuple[Pool, ...] = ("dev", "test")
ROLES: tuple[Role, ...] = ("library", "unknown")

MANIFEST_COLUMNS: tuple[str, ...] = (
    "track_id",
    "source",
    "source_url",
    "title",
    "artist",
    "license",
    "license_url",
    "duration_s",
    "sha256",
    "pool",
    "role",
    "file",
    "genre",
)
"""Columns of ``data/manifests/tracks.csv`` (docs/08 section 6.2), in the order written."""

OPTIONAL_COLUMNS = frozenset({"artist", "genre"})
"""The only columns that may be empty."""

SPLIT_SEED = 42
"""Seed of the track split (docs/08 section 6.4)."""

UNKNOWN_EVERY = 5
"""Every fifth track of a pool, in split order, is ``unknown``: 80 % library, 20 % unknown."""

MIN_QUERY_LEVEL_DBFS = -45.0
"""An excerpt quieter than this RMS level is drawn again (docs/08 section 6.5)."""

MAX_REDRAWS = 10
"""Re-draws allowed for a silent excerpt before it is recorded as skipped (docs/08 section 6.5)."""

MAX_LISTED_PROBLEMS = 10
"""``verify_files`` names at most this many problem files in its message."""

_SHA256_HEX = 64
_HEX = frozenset("0123456789abcdef")
_DB_AMPLITUDE = 20.0
_TRACK_KEY_BYTES = 8
_QUERY_SEED_BOUND = 2**62
_HASH_BLOCK = 1 << 20

MSG_NO_FILE = "manifest {path} does not exist"
MSG_BAD_HEADER = "manifest {path}: columns must be {expected}, got {got}"
MSG_EMPTY_MANIFEST = "manifest {path} has no tracks"
MSG_ROW = "manifest {path}, line {line}: {problem}"
MSG_MISSING = "{column} is empty"
MSG_BAD_POOL = "pool must be one of {pools}, got {value!r}"
MSG_BAD_ROLE = "role must be one of {roles}, got {value!r}"
MSG_BAD_DURATION = "duration_s must be a finite number > 0, got {value!r}"
MSG_BAD_SHA = "sha256 must be 64 lowercase hex digits, got {value!r}"
MSG_BAD_FILE = "file must be a relative path inside the data folder, got {value!r}"
MSG_DUPLICATE = "{column} {value!r} repeats line {first}"
MSG_FILES_BAD = "{n} of {total} dataset files are missing or changed: {problems}"
MSG_FILE_MISSING = "{file} is missing"
MSG_FILE_CHANGED = "{file} has SHA-256 {actual}, manifest says {expected}"
MSG_BAD_SEED = "seed must be a non-negative integer, got {seed!r}"
MSG_BAD_LENGTHS = "lengths must be finite and > 0, got {lengths!r}"
MSG_BAD_COUNT = "per_length must be a positive integer, got {value!r}"
MSG_BAD_SIGNAL = "signal must be a non-empty 1-D array, got shape {shape}"
MSG_BAD_RATE = "sample_rate must be a positive integer, got {value!r}"
MSG_DUPLICATE_ID = "track id {track_id!r} appears twice"
SKIP_TOO_SHORT = "track shorter than excerpt"
SKIP_SILENT = "silent after re-draws"


@dataclass(frozen=True, slots=True)
class Track:
    """One row of the dataset manifest (docs/08 section 6.2).

    Attributes:
        track_id: Stable id, e.g. ``"jamendo_123456"``.
        source: Where the track came from, e.g. ``"jamendo"``.
        source_url: Page or API address of the track.
        title: Track title.
        artist: Artist name (may be empty).
        license: Licence name, e.g. ``"CC BY-SA 3.0"``; never empty.
        license_url: Licence address; never empty.
        duration_s: Measured duration in seconds.
        sha256: SHA-256 of the file's bytes, 64 lowercase hex digits.
        pool: ``"dev"`` or ``"test"``.
        role: ``"library"`` (registered) or ``"unknown"`` (never registered).
        file: Path of the audio relative to the data folder, with ``/`` separators.
        genre: Genre used to stratify the split; may be empty.
    """

    track_id: str
    source: str
    source_url: str
    title: str
    artist: str
    license: str
    license_url: str
    duration_s: float
    sha256: str
    pool: Pool
    role: Role
    file: str
    genre: str


@dataclass(frozen=True, slots=True)
class QuerySpec:
    """One excerpt to cut from a track (docs/08 section 6.5). Stored as numbers, never as audio.

    Attributes:
        track_id: Track the excerpt comes from.
        length_s: Excerpt length in seconds.
        index: Position among the excerpts of this track and length, from 0.
        start_sample: First sample of the excerpt, at ``sample_rate``.
        sample_rate: Rate of the decoded track the start refers to.
        seed: Seed for this query's augmentation (noise, reverb).
    """

    track_id: str
    length_s: float
    index: int
    start_sample: int
    sample_rate: int
    seed: int


@dataclass(frozen=True, slots=True)
class SkippedQuery:
    """An excerpt that could not be drawn.

    Attributes:
        track_id: Track concerned.
        length_s: Requested length in seconds.
        index: Position among the excerpts of this track and length.
        reason: :data:`SKIP_TOO_SHORT` or :data:`SKIP_SILENT`.
    """

    track_id: str
    length_s: float
    index: int
    reason: str


@dataclass(frozen=True, slots=True)
class QueryPlan:
    """Excerpts drawn from one track.

    Attributes:
        queries: Excerpts in order of ``lengths``, then ``index``.
        skipped: Excerpts that could not be drawn.
    """

    queries: tuple[QuerySpec, ...]
    skipped: tuple[SkippedQuery, ...]


# ---------------------------------------------------------------------- manifest
def load_manifest(path: str | os.PathLike[str]) -> tuple[Track, ...]:
    """Read and validate the dataset manifest (docs/08 section 6.2).

    Rejects the whole file on the first problem: a missing or extra column, an empty
    licence (or any other required field), a pool or role outside the allowed values, a
    bad duration, SHA-256 or file path, or a repeated ``track_id``, ``sha256`` or ``file``.
    Only ``artist`` and ``genre`` may be empty.

    Args:
        path: CSV file with the columns :data:`MANIFEST_COLUMNS` (in any order).

    Returns:
        The tracks in file order.

    Raises:
        FileNotFoundError: ``path`` does not exist.
        ValueError: The manifest is invalid; the message names the line.
    """
    manifest = Path(path)
    if not manifest.is_file():
        raise FileNotFoundError(MSG_NO_FILE.format(path=manifest))
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if sorted(header) != sorted(MANIFEST_COLUMNS):
            raise ValueError(
                MSG_BAD_HEADER.format(path=manifest, expected=MANIFEST_COLUMNS, got=header)
            )
        tracks: list[Track] = []
        first_line: dict[tuple[str, str], int] = {}
        for line, row in enumerate(reader, start=2):
            try:
                track = _track(row)
                for column in ("track_id", "sha256", "file"):
                    key = (column, str(getattr(track, column)))
                    if key in first_line:
                        raise ValueError(
                            MSG_DUPLICATE.format(column=column, value=key[1], first=first_line[key])
                        )
                    first_line[key] = line
            except ValueError as exc:
                raise ValueError(MSG_ROW.format(path=manifest, line=line, problem=exc)) from None
            tracks.append(track)
    if not tracks:
        raise ValueError(MSG_EMPTY_MANIFEST.format(path=manifest))
    return tuple(tracks)


def _track(row: Mapping[str, str | None]) -> Track:
    """Validate one manifest row."""
    values = {column: (row.get(column) or "").strip() for column in MANIFEST_COLUMNS}
    for column in MANIFEST_COLUMNS:
        if column not in OPTIONAL_COLUMNS and not values[column]:
            raise ValueError(MSG_MISSING.format(column=column))
    if values["pool"] not in POOLS:
        raise ValueError(MSG_BAD_POOL.format(pools=POOLS, value=values["pool"]))
    if values["role"] not in ROLES:
        raise ValueError(MSG_BAD_ROLE.format(roles=ROLES, value=values["role"]))
    try:
        duration = float(values["duration_s"])
    except ValueError:
        duration = math.nan
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(MSG_BAD_DURATION.format(value=values["duration_s"]))
    digest = values["sha256"]
    if len(digest) != _SHA256_HEX or not set(digest) <= _HEX:
        raise ValueError(MSG_BAD_SHA.format(value=digest))
    relative = PurePosixPath(values["file"])
    if relative.is_absolute() or ".." in relative.parts or "\\" in values["file"]:
        raise ValueError(MSG_BAD_FILE.format(value=values["file"]))
    return Track(
        track_id=values["track_id"],
        source=values["source"],
        source_url=values["source_url"],
        title=values["title"],
        artist=values["artist"],
        license=values["license"],
        license_url=values["license_url"],
        duration_s=duration,
        sha256=digest,
        pool=values["pool"],
        role=values["role"],
        file=values["file"],
        genre=values["genre"],
    )


def write_manifest(path: str | os.PathLike[str], tracks: Iterable[Track]) -> None:
    """Write tracks as a manifest, sorted by ``track_id``, so equal sets give equal files.

    Args:
        path: Destination CSV file; replaced if it exists.
        tracks: Tracks to write.
    """
    rows = sorted(tracks, key=lambda track: track.track_id)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for track in rows:
            writer.writerow({**asdict(track), "duration_s": repr(track.duration_s)})


def file_sha256(path: str | os.PathLike[str]) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def verify_files(tracks: Sequence[Track], data_dir: str | os.PathLike[str]) -> None:
    """Check that every track's file exists under ``data_dir`` with the recorded SHA-256.

    Run before any evaluation (docs/08 section 6.2), so a changed or missing file cannot
    silently change a result.

    Args:
        tracks: Tracks to check.
        data_dir: The data folder the ``file`` paths are relative to.

    Raises:
        ValueError: Some files are missing or changed; the first
            :data:`MAX_LISTED_PROBLEMS` are named.
    """
    root = Path(data_dir)
    problems: list[str] = []
    for track in tracks:
        location = root / track.file
        if not location.is_file():
            problems.append(MSG_FILE_MISSING.format(file=track.file))
            continue
        actual = file_sha256(location)
        if actual != track.sha256:
            problems.append(
                MSG_FILE_CHANGED.format(file=track.file, actual=actual, expected=track.sha256)
            )
    if problems:
        raise ValueError(
            MSG_FILES_BAD.format(
                n=len(problems),
                total=len(tracks),
                problems="; ".join(problems[:MAX_LISTED_PROBLEMS]),
            )
        )


# ---------------------------------------------------------------------- split
def split_tracks(
    tracks: Sequence[tuple[str, str]], seed: int = SPLIT_SEED
) -> dict[str, tuple[Pool, Role]]:
    """Assign each track a pool and a role (docs/08 section 6.4).

    Tracks are grouped by genre (an empty genre is a group of its own). Groups are taken
    in sorted order, and each group's ids, sorted, are shuffled with one seeded generator.
    Walking that order, tracks alternate ``dev``, ``test``, so the pools differ by at most
    one track; within a pool, every fifth track is ``unknown`` (80 / 20). The result does
    not depend on the input order.

    Args:
        tracks: ``(track_id, genre)`` pairs.
        seed: Split seed; :data:`SPLIT_SEED` by default.

    Returns:
        ``track_id`` to ``(pool, role)``.

    Raises:
        ValueError: A ``track_id`` repeats, or ``seed`` is not a non-negative integer.
    """
    _check_seed(seed)
    genres: dict[str, list[str]] = {}
    seen: set[str] = set()
    for track_id, genre in tracks:
        if track_id in seen:
            raise ValueError(MSG_DUPLICATE_ID.format(track_id=track_id))
        seen.add(track_id)
        genres.setdefault(genre, []).append(track_id)
    rng = np.random.default_rng(seed)
    order: list[str] = []
    for genre in sorted(genres):
        members = sorted(genres[genre])
        order.extend(members[i] for i in rng.permutation(len(members)))
    assignment: dict[str, tuple[Pool, Role]] = {}
    taken = dict.fromkeys(POOLS, 0)
    for i, track_id in enumerate(order):
        pool = POOLS[i % len(POOLS)]
        is_unknown = taken[pool] % UNKNOWN_EVERY == UNKNOWN_EVERY - 1
        role: Role = "unknown" if is_unknown else "library"
        taken[pool] += 1
        assignment[track_id] = (pool, role)
    return assignment


# ---------------------------------------------------------------------- queries
def make_queries(
    track_id: str,
    signal: npt.ArrayLike,
    sample_rate: int,
    lengths: Sequence[float],
    per_length: int,
    seed: int,
) -> QueryPlan:
    """Draw seeded excerpts of one track (docs/08 section 6.5).

    For each length, ``per_length`` start samples are drawn uniformly from
    ``[0, n - round(length * sample_rate)]``. An excerpt whose RMS level is below
    :data:`MIN_QUERY_LEVEL_DBFS` is drawn again, up to :data:`MAX_REDRAWS` times; if it is
    still silent, or the track is shorter than the excerpt, it is recorded as skipped. Each
    track gets its own generator, seeded by ``seed`` and the track id, so adding a track
    never changes another track's excerpts.

    Args:
        track_id: Track id (also seeds the generator).
        signal: The decoded track, mono, shape ``(n,)``.
        sample_rate: Its rate in Hz.
        lengths: Excerpt lengths in seconds, e.g. ``(10, 5, 3, 2)``.
        per_length: Excerpts per length, e.g. 5.
        seed: Query seed.

    Returns:
        The drawn and skipped excerpts.

    Raises:
        ValueError: Bad signal, rate, lengths, count or seed.
    """
    samples = np.asarray(signal, dtype=np.float64)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError(MSG_BAD_SIGNAL.format(shape=samples.shape))
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate < 1:
        raise ValueError(MSG_BAD_RATE.format(value=sample_rate))
    if not lengths or not all(math.isfinite(x) and x > 0 for x in lengths):
        raise ValueError(MSG_BAD_LENGTHS.format(lengths=lengths))
    if isinstance(per_length, bool) or not isinstance(per_length, int) or per_length < 1:
        raise ValueError(MSG_BAD_COUNT.format(value=per_length))
    _check_seed(seed)
    rng = np.random.default_rng([seed, _track_key(track_id)])
    queries: list[QuerySpec] = []
    skipped: list[SkippedQuery] = []
    for length_s in lengths:
        n_excerpt = round(length_s * sample_rate)
        for index in range(per_length):
            if n_excerpt < 1 or n_excerpt > samples.size:
                skipped.append(SkippedQuery(track_id, length_s, index, SKIP_TOO_SHORT))
                continue
            start = _draw_start(samples, n_excerpt, rng)
            query_seed = int(rng.integers(_QUERY_SEED_BOUND))
            if start is None:
                skipped.append(SkippedQuery(track_id, length_s, index, SKIP_SILENT))
                continue
            queries.append(QuerySpec(track_id, length_s, index, start, sample_rate, query_seed))
    return QueryPlan(tuple(queries), tuple(skipped))


def queries_digest(queries: Iterable[QuerySpec]) -> str:
    """SHA-256 of the queries as canonical JSON: equal plans give equal digests."""
    text = json.dumps([asdict(query) for query in queries], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _draw_start(
    samples: npt.NDArray[np.float64], n_excerpt: int, rng: np.random.Generator
) -> int | None:
    """Draw a start whose excerpt is loud enough; ``None`` after the allowed re-draws."""
    for _ in range(1 + MAX_REDRAWS):
        start = int(rng.integers(samples.size - n_excerpt + 1))
        excerpt = samples[start : start + n_excerpt]
        rms = math.sqrt(float(np.mean(excerpt**2)))
        if rms > 0 and _DB_AMPLITUDE * math.log10(rms) >= MIN_QUERY_LEVEL_DBFS:
            return start
    return None


def _track_key(track_id: str) -> int:
    """A stable integer from a track id, to seed that track's generator."""
    digest = hashlib.sha256(track_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:_TRACK_KEY_BYTES], "big")


def _check_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(MSG_BAD_SEED.format(seed=seed))
