"""Shared immutable data types and Protocols.

Specified in docs/07 sections 3 and 5. These types are the contract between modules that
are built in separate phases: a producer and a consumer integrate because both follow the
shapes, dtypes, and orderings documented here.

All data types are frozen dataclasses. Arrays stored in them are treated as read-only:
producers set ``array.flags.writeable = False`` (docs/07 section 1).
"""

from __future__ import annotations

import io
import math
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from numpy.lib.npyio import NpzFile

from sonic_fingerprint.config import MAX_HASH_BITS
from sonic_fingerprint.errors import SerializationError

_AMPLITUDE_DB_FACTOR = 20.0  # dB of an amplitude ratio r is 20 * log10(r)

FINGERPRINT_FORMAT_VERSION = 1  # docs/05 section 8
FINGERPRINT_ENTRIES = frozenset(
    {"format_version", "hashes", "anchor_frames", "n_peaks", "duration_s", "config_id"}
)
MSG_BAD_FINGERPRINT = "not a valid serialised fingerprint: {reason}"
_ARCHIVE_ERRORS = (OSError, ValueError, EOFError, zipfile.BadZipFile)
_HASH_KEY_SHIFT = 32  # (anchor_frame << 32) | hash orders landmarks; hashes are 32-bit


# ----------------------------------------------------------------------- audio
@dataclass(frozen=True, slots=True)
class AudioMetadata:
    """Facts about an audio source, gathered by the loader (docs/04 section 3).

    Attributes:
        format: Container format: ``"WAV"``, ``"FLAC"``, ``"OGG"`` or ``"MP3"``.
        subtype: Sample encoding, for example ``"PCM_16"``.
        sample_rate: Sampling rate in Hz, greater than 0.
        n_channels: Number of channels, at least 1.
        n_samples: Samples per channel, at least 1.
        duration_s: ``n_samples / sample_rate`` in seconds.
        file_size_bytes: Size of the source in bytes.
        content_sha256: 64 lowercase hex characters; SHA-256 of the source bytes.
        source_name: File *name* without directories, or ``"<memory>"``.
    """

    format: str
    subtype: str
    sample_rate: int
    n_channels: int
    n_samples: int
    duration_s: float
    file_size_bytes: int
    content_sha256: str
    source_name: str


@dataclass(frozen=True, slots=True)
class AudioData:
    """Decoded audio as produced by ``load_audio``.

    Attributes:
        samples: ``float32`` array of shape ``(n_samples, n_channels)``; finite; read-only.
        sample_rate: Sampling rate in Hz.
        metadata: Facts about the source.
    """

    samples: npt.NDArray[np.float32]
    sample_rate: int
    metadata: AudioMetadata


@dataclass(frozen=True, slots=True)
class PreparedAudio:
    """Audio canonicalised for analysis (docs/04 sections 5-8).

    Attributes:
        samples: ``float32`` array of shape ``(n,)``; finite; ``max|x| == 1.0`` within
            ``1e-6``; read-only.
        sample_rate: Equals ``FingerprintConfig.sample_rate``.
        source_sample_rate: Sample rate of the original audio in Hz.
        source_n_channels: Channel count of the original audio.
        scale_factor: ``1 / original peak``; the gain applied by peak normalisation.
        source_name: File name (or ``"<memory>"``) the audio came from.
    """

    samples: npt.NDArray[np.float32]
    sample_rate: int
    source_sample_rate: int
    source_n_channels: int
    scale_factor: float
    source_name: str

    @property
    def duration_s(self) -> float:
        """Duration in seconds, ``len(samples) / sample_rate``."""
        return len(self.samples) / self.sample_rate


# ------------------------------------------------------------ signal processing
@dataclass(frozen=True, slots=True)
class Spectrogram:
    """Log-magnitude spectrogram (docs/05 section 3).

    Attributes:
        db: ``float32`` array of shape ``(n_bins, n_frames)`` in dB relative to its own
            maximum, so ``max == 0``; read-only.
        frequencies_hz: ``float64`` array ``(n_bins,)``; ``b * fs / n_fft``.
        times_s: ``float64`` array ``(n_frames,)``; frame *centre* times
            ``(k * H + N / 2) / fs``.
        sample_rate: Sampling rate in Hz.
        n_fft: Window length in samples.
        hop_length: Hop in samples.
    """

    db: npt.NDArray[np.float32]
    frequencies_hz: npt.NDArray[np.float64]
    times_s: npt.NDArray[np.float64]
    sample_rate: int
    n_fft: int
    hop_length: int


@dataclass(frozen=True, slots=True)
class PeakSet:
    """Sparse spectral peaks (docs/05 section 5).

    Invariants: the three arrays have equal length; sorted by ``(frames, bins)``; each
    ``(frame, bin)`` pair is unique.

    Attributes:
        frames: ``int32`` array ``(n_peaks,)``; frame index ``k``.
        bins: ``int32`` array ``(n_peaks,)``; bin index ``b``.
        magnitudes_db: ``float32`` array ``(n_peaks,)``; ``S[b, k]``, at most 0.
    """

    frames: npt.NDArray[np.int32]
    bins: npt.NDArray[np.int32]
    magnitudes_db: npt.NDArray[np.float32]

    def __len__(self) -> int:
        """Return the number of peaks."""
        return len(self.frames)

    def to_records(self, spec: Spectrogram) -> list[dict[str, float]]:
        """Export as ``[{"time": s, "frequency": Hz, "magnitude": linear in (0, 1]}, ...]``.

        Args:
            spec: The spectrogram the peaks were detected in; supplies the axes.

        Returns:
            One dictionary per peak, in peak order: ``time`` is the frame-centre time in
            seconds, ``frequency`` the bin frequency in Hz, and ``magnitude`` the linear
            level ``10 ** (dB / 20)`` relative to the spectrogram's maximum.
        """
        times_s = spec.times_s[self.frames]
        frequencies_hz = spec.frequencies_hz[self.bins]
        linear = 10.0 ** (self.magnitudes_db.astype(np.float64) / _AMPLITUDE_DB_FACTOR)
        return [
            {"time": float(t), "frequency": float(f), "magnitude": float(m)}
            for t, f, m in zip(times_s, frequencies_hz, linear, strict=True)
        ]


# ------------------------------------------------------------------ fingerprint
@dataclass(frozen=True, slots=True)
class Fingerprint:
    """A set of landmark hashes with their anchor times (docs/05 section 8).

    Invariants: equal lengths; sorted and unique by ``(anchor_frames, hashes)``; every
    hash is below ``2**31``; ``anchor_frames >= 0``.

    Attributes:
        hashes: ``uint32`` array ``(n,)``; packed hashes.
        anchor_frames: ``int32`` array ``(n,)``; anchor frame index of each landmark.
        n_peaks: Peaks the landmarks were built from.
        duration_s: Duration in seconds of the fingerprinted audio.
        config_id: ``FingerprintConfig.config_id`` that produced it.
    """

    hashes: npt.NDArray[np.uint32]
    anchor_frames: npt.NDArray[np.int32]
    n_peaks: int
    duration_s: float
    config_id: str

    def __len__(self) -> int:
        """Return the number of landmarks."""
        return len(self.hashes)

    def to_bytes(self) -> bytes:
        """Serialise to an uncompressed ``numpy.savez`` archive without pickle (docs/05 §8).

        The archive holds no object arrays, so it never needs pickle to read. Its zip
        entries carry the time of writing, so two calls can differ in bytes; they decode
        to the same fields.

        Returns:
            Bytes that :meth:`from_bytes` reads back bit-exactly.
        """
        buffer = io.BytesIO()
        np.savez(
            buffer,
            format_version=np.int64(FINGERPRINT_FORMAT_VERSION),
            hashes=self.hashes,
            anchor_frames=self.anchor_frames,
            n_peaks=np.int64(self.n_peaks),
            duration_s=np.float64(self.duration_s),
            config_id=np.str_(self.config_id),
        )
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> Fingerprint:
        """Reconstruct a fingerprint serialised by :meth:`to_bytes`.

        Reads with ``allow_pickle=False`` and checks every entry's dtype and shape and the
        fingerprint invariants before building the object.

        Args:
            data: Bytes produced by :meth:`to_bytes`.

        Returns:
            The reconstructed fingerprint; its arrays are read-only.

        Raises:
            SerializationError: The data is not an archive, has a missing or extra entry,
                an unknown ``format_version``, an entry of the wrong dtype or shape, or
                breaks an invariant.
        """
        try:
            loaded = np.load(io.BytesIO(data), allow_pickle=False)
        except _ARCHIVE_ERRORS as exc:
            raise SerializationError(MSG_BAD_FINGERPRINT.format(reason=exc)) from exc
        if not isinstance(loaded, NpzFile):  # a bare .npy array, not an archive
            raise SerializationError(MSG_BAD_FINGERPRINT.format(reason="not an .npz archive"))
        with loaded as archive:
            try:
                return _fingerprint_from_archive(archive)
            except _ARCHIVE_ERRORS as exc:  # a damaged or pickled entry
                raise SerializationError(MSG_BAD_FINGERPRINT.format(reason=exc)) from exc


def _fingerprint_from_archive(archive: NpzFile) -> Fingerprint:
    """Check an opened archive's entries and invariants, and build the fingerprint.

    Raises:
        SerializationError: An entry is missing, extra, of the wrong dtype or shape, or the
            values break a ``Fingerprint`` invariant.
    """
    names = set(archive.files)
    if names != FINGERPRINT_ENTRIES:
        missing = sorted(FINGERPRINT_ENTRIES - names)
        extra = sorted(names - FINGERPRINT_ENTRIES)
        raise SerializationError(
            MSG_BAD_FINGERPRINT.format(reason=f"missing entries {missing}, extra entries {extra}")
        )
    version = _scalar(archive, "format_version", "i")
    if version != FINGERPRINT_FORMAT_VERSION:
        raise SerializationError(
            MSG_BAD_FINGERPRINT.format(
                reason=f"format_version {version} (this version reads {FINGERPRINT_FORMAT_VERSION})"
            )
        )
    hashes = _vector(archive, "hashes", np.dtype(np.uint32))
    anchor_frames = _vector(archive, "anchor_frames", np.dtype(np.int32))
    n_peaks = int(_scalar(archive, "n_peaks", "i"))
    duration_s = float(_scalar(archive, "duration_s", "f"))
    config_id = str(_scalar(archive, "config_id", "U"))

    problem = None
    if len(hashes) != len(anchor_frames):
        problem = f"{len(hashes)} hashes but {len(anchor_frames)} anchor frames"
    elif len(hashes) and int(hashes.max()) >= 1 << MAX_HASH_BITS:
        problem = f"a hash is not below 2**{MAX_HASH_BITS}"
    elif len(anchor_frames) and int(anchor_frames.min()) < 0:
        problem = "an anchor frame is negative"
    elif np.any(np.diff((anchor_frames.astype(np.int64) << _HASH_KEY_SHIFT) | hashes) <= 0):
        problem = "landmarks are not sorted and unique by (anchor_frame, hash)"
    elif n_peaks < 0:
        problem = f"n_peaks is {n_peaks}"
    elif not (math.isfinite(duration_s) and duration_s >= 0):
        problem = f"duration_s is {duration_s}"
    if problem is not None:
        raise SerializationError(MSG_BAD_FINGERPRINT.format(reason=problem))

    hashes.flags.writeable = False
    anchor_frames.flags.writeable = False
    return Fingerprint(hashes, anchor_frames, n_peaks, duration_s, config_id)


def _scalar(archive: NpzFile, name: str, kind: str) -> np.generic:
    """Return the 0-d entry ``name`` as a NumPy scalar if its dtype kind is ``kind``."""
    value = archive[name]
    if value.shape != () or value.dtype.kind != kind:
        raise SerializationError(
            MSG_BAD_FINGERPRINT.format(
                reason=f"{name} has dtype {value.dtype} and shape {value.shape}, "
                f"expected a 0-d array of kind {kind!r}"
            )
        )
    return value[()]  # type: ignore[no-any-return]


def _vector(archive: NpzFile, name: str, dtype: np.dtype[Any]) -> npt.NDArray[Any]:
    """Return the 1-d entry ``name`` if it has exactly ``dtype``."""
    value = archive[name]
    if value.ndim != 1 or value.dtype != dtype:
        raise SerializationError(
            MSG_BAD_FINGERPRINT.format(
                reason=f"{name} has dtype {value.dtype} and shape {value.shape}, "
                f"expected 1-d {dtype}"
            )
        )
    return value  # type: ignore[no-any-return]


@dataclass(frozen=True, slots=True)
class AnalysisArtifacts:
    """Every intermediate the Fingerprint Explorer needs.

    Attributes:
        prepared: The canonicalised audio.
        spectrogram: Its log-magnitude spectrogram.
        peaks: Peaks detected in the spectrogram.
        fingerprint: The fingerprint built from the peaks.
        timings_ms: Wall-clock milliseconds per stage, keys ``preprocess``, ``stft``,
            ``peaks``, ``hashing`` (docs/07 section 9); empty when not measured.
    """

    prepared: PreparedAudio
    spectrogram: Spectrogram
    peaks: PeakSet
    fingerprint: Fingerprint
    timings_ms: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------- storage
@dataclass(frozen=True, slots=True)
class Song:
    """A registered reference song (docs/06 section 3).

    Attributes:
        id: Database id; unique among current rows only (docs/06 section 3).
        title: Song title.
        artist: Artist name (may be empty).
        file_path: Location of the reference audio, or ``None``.
        duration_s: Duration in seconds.
        content_sha256: SHA-256 of the reference audio bytes.
        n_fingerprints: Number of stored landmark rows.
        created_at: ISO-8601 UTC timestamp.
    """

    id: int
    title: str
    artist: str
    file_path: str | None
    duration_s: float
    content_sha256: str
    n_fingerprints: int
    created_at: str


@dataclass(frozen=True, slots=True)
class HashHits:
    """Stored rows whose hash matched a query hash.

    Attributes:
        hashes: ``int64`` array ``(m,)``, sorted ascending (then ``song_id``, ``anchor_frame``).
        song_ids: ``int64`` array ``(m,)``.
        anchor_frames: ``int64`` array ``(m,)``.
    """

    hashes: npt.NDArray[np.int64]
    song_ids: npt.NDArray[np.int64]
    anchor_frames: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class LibraryStats:
    """Summary of a fingerprint library.

    Attributes:
        n_songs: Number of registered songs.
        n_fingerprints: Number of stored landmark rows.
        total_duration_s: Sum of song durations in seconds.
        db_size_bytes: Database file size, or ``None`` for an in-memory database.
        schema_version: Database schema version.
        config_id: ``config_id`` of the fingerprint configuration the library was built with.
    """

    n_songs: int
    n_fingerprints: int
    total_duration_s: float
    db_size_bytes: int | None
    schema_version: int
    config_id: str


@dataclass(frozen=True, slots=True)
class RecognitionLogEntry:
    """One row of the ``recognition_log`` table (schema v2, docs/06 section 8).

    Fields mirror the table columns. ``id`` is last because it has a default: it is
    ``None`` for an entry about to be appended and set when read back.

    Attributes:
        queried_at: ISO-8601 UTC timestamp.
        query_label: File *name* of the query, never a path; may be ``None``.
        query_duration_s: Query duration in seconds.
        status: A :class:`MatchStatus` value as a string.
        song_id: Matched song id, or ``None`` (also after the song was removed).
        votes: Votes of the best candidate, if any.
        runner_up_votes: Votes of the second candidate, if any.
        n_query_landmarks: Landmarks in the query fingerprint.
        latency_ms: Total recognition latency in milliseconds.
        id: Row id; ``None`` before the row is stored.
    """

    queried_at: str
    query_label: str | None
    query_duration_s: float
    status: str
    song_id: int | None
    votes: int | None
    runner_up_votes: int | None
    n_query_landmarks: int
    latency_ms: float
    id: int | None = None


@dataclass(frozen=True, slots=True)
class IntegrityCheck:
    """Outcome of one database integrity check (docs/06 section 10).

    Attributes:
        name: Check name.
        passed: Whether it passed.
        detail: What was found, including offending ids on failure.
    """

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True, slots=True)
class IntegrityReport:
    """Outcome of ``verify_integrity``.

    Attributes:
        ok: ``True`` when every check passed.
        checks: Every check in the order it ran.
    """

    ok: bool
    checks: tuple[IntegrityCheck, ...]


# ---------------------------------------------------------------------- results
class MatchStatus(str, Enum):  # noqa: UP042  (docs/07 section 3 specifies `(str, Enum)`)
    """Outcome class of an identification (docs/05 section 10.2)."""

    STRONG_MATCH = "STRONG_MATCH"
    WEAK_MATCH = "WEAK_MATCH"
    NO_MATCH = "NO_MATCH"


@dataclass(frozen=True, slots=True)
class MatchCandidate:
    """A ranked candidate song for a query.

    Attributes:
        song_id: Candidate song id.
        title: Song title.
        artist: Artist name.
        votes: Windowed offset votes (docs/05 section 9.2).
        unique_landmarks: Distinct query landmarks in the winning window.
        offset_frames: Mode offset within the window, in frames.
        offset_seconds: ``offset_frames * hop / fs``.
        confidence_score: In ``[0, 1]``. A heuristic, **not a probability** (docs/05 section 10.3).
    """

    song_id: int
    title: str
    artist: str
    votes: int
    unique_landmarks: int
    offset_frames: int
    offset_seconds: float
    confidence_score: float


@dataclass(frozen=True, slots=True)
class MatchDiagnostics:
    """Why an identification came out as it did.

    Attributes:
        n_query_landmarks: Landmarks in the query fingerprint.
        n_unique_query_hashes: Distinct hashes among them.
        n_hash_hits: Rows returned by the index lookup.
        n_candidate_songs: Songs with at least one hash hit.
        best_votes: Votes of the best candidate.
        runner_up_votes: Votes of the second candidate.
        vote_ratio: ``best / max(runner_up, 1)``.
        reason: One of ``"strong"``, ``"weak"``, ``"below_min_votes"``,
            ``"ambiguous_candidates"``, ``"no_hash_hits"``, ``"insufficient_landmarks"``.
        timings_ms: Stage name to milliseconds (keys listed in docs/07 section 9).
    """

    n_query_landmarks: int
    n_unique_query_hashes: int
    n_hash_hits: int
    n_candidate_songs: int
    best_votes: int
    runner_up_votes: int
    vote_ratio: float
    reason: str
    timings_ms: dict[str, float]


@dataclass(frozen=True, slots=True)
class RecognitionResult:
    """The result of identifying one query.

    Attributes:
        status: Outcome class.
        best: Best candidate; ``None`` if and only if ``status`` is ``NO_MATCH``.
        candidates: Ranked candidates, at most ``top_k``; may be non-empty for ``NO_MATCH``.
        diagnostics: Why the result came out as it did.
        query_duration_s: Duration of the query audio in seconds.
        config_id: ``config_id`` of the fingerprint configuration used.
    """

    status: MatchStatus
    best: MatchCandidate | None
    candidates: tuple[MatchCandidate, ...]
    diagnostics: MatchDiagnostics
    query_duration_s: float
    config_id: str


# -------------------------------------------------------------------- protocols
class HashIndex(Protocol):
    """Source of stored landmark rows, searched by hash (docs/07 section 5)."""

    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Return every stored row whose hash is in ``hashes``.

        Duplicates in the argument are ignored. The result arrays have equal length and
        are sorted by ``(hash, song_id, anchor_frame)``.

        Args:
            hashes: ``int64`` array of query hashes.

        Returns:
            The matching stored rows.
        """
        ...


class SongCatalog(Protocol):
    """Source of song metadata (docs/07 section 5)."""

    def get_songs(self, song_ids: Sequence[int]) -> dict[int, Song]:
        """Return the songs with the given ids.

        Missing ids are simply absent from the result; no exception is raised.

        Args:
            song_ids: Song ids to fetch.

        Returns:
            Mapping of id to song.
        """
        ...
