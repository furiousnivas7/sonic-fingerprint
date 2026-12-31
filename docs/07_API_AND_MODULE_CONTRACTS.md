# 07 — API and Module Contracts

| | |
|---|---|
| **Document ID** | SF-07 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | [02](02_SYSTEM_ARCHITECTURE.md), [03](03_TECHNICAL_SPECIFICATION.md), [04](04_AUDIO_PROCESSING_SPEC.md), [05](05_FINGERPRINT_ALGORITHM.md), [06](06_DATABASE_DESIGN.md) |
| **Defines** | Exceptions, shared data types, function and class signatures, preconditions, postconditions |

> **This document is the interface of record.** Implementations must match these signatures, types, shapes, dtypes, and exceptions. If an implementation needs a different contract, **stop**, propose the change, and update this document (and the affected specs) before changing code — never silently ([CLAUDE.md](../CLAUDE.md), §Contracts). The code below is the *contract*, not the implementation: bodies are `...`.

---

## 1. Conventions

- Python 3.11, `from __future__ import annotations`, full type hints, `mypy --strict`.
- NumPy typing: `npt.NDArray[np.float32]` etc. Shapes and dtypes are part of the contract and stated in docstrings.
- All data types are `@dataclass(frozen=True, slots=True)`. Arrays inside frozen dataclasses are treated as **read-only**: producers set `array.flags.writeable = False`.
- "Raises" lists are exhaustive for expected failures. Programming errors (wrong types) may raise `TypeError`/`ValueError` and are not part of the contract.
- Public API = names re-exported in `sonic_fingerprint/__init__.py` (§9.1). Everything else is internal and may change within a phase.

## 2. Exception hierarchy (`errors.py`)

```python
class SonicFingerprintError(Exception): ...                        # base of everything we raise

class ConfigurationError(SonicFingerprintError): ...                # invalid/unknown config values

class AudioError(SonicFingerprintError): ...
class AudioFileNotFoundError(AudioError): ...
class EmptyAudioError(AudioError): ...
class UnsupportedFormatError(AudioError): ...
class CorruptAudioError(AudioError): ...
class AudioTooShortError(AudioError): ...                          # attrs: duration_s, minimum_s
class AudioTooLongError(AudioError): ...                           # attrs: duration_s, maximum_s
class SilentAudioError(AudioError): ...

class ProcessingError(SonicFingerprintError): ...
class SignalTooShortError(ProcessingError): ...                    # fewer samples than n_fft

class FingerprintError(SonicFingerprintError): ...                 # hash field out of range, etc.
class InsufficientLandmarksError(FingerprintError): ...            # attrs: n_landmarks, minimum
class SerializationError(FingerprintError): ...

class DatabaseError(SonicFingerprintError): ...
class DuplicateSongError(DatabaseError): ...                       # attr: existing_song_id
class SongNotFoundError(DatabaseError): ...                        # attr: song_id
class SchemaVersionError(DatabaseError): ...                       # DB newer than code
class ConfigMismatchError(DatabaseError): ...                      # attrs: db_config_id, active_config_id
class DatabaseBusyError(DatabaseError): ...
```

Rules: every exception carries a human-readable message following the templates in [04](04_AUDIO_PROCESSING_SPEC.md) §9; attributes listed above are set; wrapped third-party errors use `raise … from exc`.

## 3. Shared data types (`models.py`)

```python
import numpy as np
import numpy.typing as npt
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

# ---------- audio ----------
@dataclass(frozen=True, slots=True)
class AudioMetadata:
    format: str                 # "WAV" | "FLAC" | "OGG" | "MP3"
    subtype: str                # e.g. "PCM_16"
    sample_rate: int            # Hz, > 0
    n_channels: int             # >= 1
    n_samples: int              # >= 1 (per channel)
    duration_s: float           # n_samples / sample_rate
    file_size_bytes: int
    content_sha256: str         # 64 lowercase hex chars
    source_name: str            # file NAME (no directories) or "<memory>"

@dataclass(frozen=True, slots=True)
class AudioData:
    samples: npt.NDArray[np.float32]   # (n_samples, n_channels), finite, read-only
    sample_rate: int
    metadata: AudioMetadata

@dataclass(frozen=True, slots=True)
class PreparedAudio:
    samples: npt.NDArray[np.float32]   # (n,), finite, max|x| == 1.0 (±1e-6), read-only
    sample_rate: int                   # == FingerprintConfig.sample_rate
    source_sample_rate: int
    source_n_channels: int
    scale_factor: float                # 1 / original peak
    source_name: str
    @property
    def duration_s(self) -> float: ...        # len(samples) / sample_rate

# ---------- signal processing ----------
@dataclass(frozen=True, slots=True)
class Spectrogram:
    db: npt.NDArray[np.float32]        # (n_bins, n_frames), dB re max, max == 0, read-only
    frequencies_hz: npt.NDArray[np.float64]   # (n_bins,)  b * fs / n_fft
    times_s: npt.NDArray[np.float64]          # (n_frames,) frame CENTRE times (k*H + N/2) / fs
    sample_rate: int
    n_fft: int
    hop_length: int

@dataclass(frozen=True, slots=True)
class PeakSet:
    frames: npt.NDArray[np.int32]      # (n_peaks,)   frame index k
    bins: npt.NDArray[np.int32]        # (n_peaks,)   bin index b
    magnitudes_db: npt.NDArray[np.float32]   # (n_peaks,)  S[b,k], <= 0
    # invariants: equal length; sorted by (frames, bins); unique (frame, bin)
    def __len__(self) -> int: ...
    def to_records(self, spec: Spectrogram) -> list[dict[str, float]]:
        """[{"time": s, "frequency": Hz, "magnitude": linear in (0,1]}, ...] — illustrative/export form.
        In peak order; time = spec.times_s[frame] (frame centre), frequency = spec.frequencies_hz[bin],
        magnitude = 10 ** (magnitudes_db / 20); Python floats. `spec` must be the one the peaks came from."""

# ---------- fingerprint ----------
@dataclass(frozen=True, slots=True)
class Fingerprint:
    hashes: npt.NDArray[np.uint32]         # (n,)  each < 2**31
    anchor_frames: npt.NDArray[np.int32]   # (n,)  >= 0
    n_peaks: int
    duration_s: float
    config_id: str                         # FingerprintConfig.config_id
    # invariants: equal length; sorted and unique by (anchor_frames, hashes)
    def __len__(self) -> int: ...
    def to_bytes(self) -> bytes: ...                       # uncompressed np.savez; no object arrays
    @classmethod
    def from_bytes(cls, data: bytes) -> "Fingerprint": ...  # np.load(allow_pickle=False); raises SerializationError

@dataclass(frozen=True, slots=True)
class AnalysisArtifacts:                   # everything the Fingerprint Explorer needs
    prepared: PreparedAudio
    spectrogram: Spectrogram
    peaks: PeakSet
    fingerprint: Fingerprint
    timings_ms: dict[str, float] = {}       # (field(default_factory=dict)) ms per stage: preprocess, stft, peaks, hashing (Phase 08)

# ---------- storage ----------
@dataclass(frozen=True, slots=True)
class Song:
    id: int
    title: str
    artist: str
    file_path: str | None
    duration_s: float
    content_sha256: str
    n_fingerprints: int
    created_at: str                        # ISO-8601 UTC

@dataclass(frozen=True, slots=True)
class HashHits:
    hashes: npt.NDArray[np.int64]          # (m,)  SORTED ascending (then song_id, anchor_frame)
    song_ids: npt.NDArray[np.int64]        # (m,)
    anchor_frames: npt.NDArray[np.int64]   # (m,)

@dataclass(frozen=True, slots=True)
class LibraryStats:
    n_songs: int
    n_fingerprints: int
    total_duration_s: float
    db_size_bytes: int | None
    schema_version: int
    config_id: str

# ---------- results ----------
class MatchStatus(str, Enum):
    STRONG_MATCH = "STRONG_MATCH"
    WEAK_MATCH = "WEAK_MATCH"
    NO_MATCH = "NO_MATCH"

@dataclass(frozen=True, slots=True)
class MatchCandidate:
    song_id: int
    title: str
    artist: str
    votes: int                  # windowed offset votes (05 §9.2)
    unique_landmarks: int       # distinct query landmarks in the winning window
    offset_frames: int          # mode offset in the window
    offset_seconds: float       # offset_frames * hop / fs
    confidence_score: float     # in [0, 1]; heuristic, NOT a probability (05 §10.3)

@dataclass(frozen=True, slots=True)
class MatchDiagnostics:
    n_query_landmarks: int
    n_unique_query_hashes: int
    n_hash_hits: int                       # rows returned by lookup
    n_candidate_songs: int                 # songs with >= 1 pair
    best_votes: int
    runner_up_votes: int
    vote_ratio: float                      # best / max(runner_up, 1)
    reason: str                            # "strong"|"weak"|"below_min_votes"|"ambiguous_candidates"|
                                           # "no_hash_hits"|"insufficient_landmarks"
    timings_ms: dict[str, float]           # stage -> ms; keys listed in §9 (engine adds load…hashing)

@dataclass(frozen=True, slots=True)
class RecognitionResult:
    status: MatchStatus
    best: MatchCandidate | None            # None iff status == NO_MATCH
    candidates: tuple[MatchCandidate, ...] # ranked, length <= top_k; may be non-empty when NO_MATCH
    diagnostics: MatchDiagnostics
    query_duration_s: float
    config_id: str
```

## 4. Stage functions

### 4.1 `audio/loader.py`

```python
SUPPORTED_FORMATS: frozenset[str]            # {"WAV", "FLAC", "OGG", "MP3"}

def load_audio(source: str | os.PathLike[str] | BinaryIO, config: AudioConfig) -> AudioData:
    """Validate and decode. Algorithm: 04 §3.3.
    Pre: if BinaryIO, it is seekable.
    Post: samples float32 (n, ch), finite, read-only; metadata consistent; source unmodified.
    Raises: AudioFileNotFoundError, EmptyAudioError, UnsupportedFormatError, CorruptAudioError,
            AudioTooShortError, AudioTooLongError."""
```

### 4.2 `audio/preprocessing.py`

```python
def preprocess_audio(audio: AudioData, config: FingerprintConfig, audio_config: AudioConfig) -> PreparedAudio:
    """mono -> resample -> [high-pass] -> peak-normalise.   04 §5–§8.
    Pre: audio satisfies AudioData invariants; if config.highpass_hz is set, the resampled
         signal has more than 15 samples (sosfiltfilt pad length, 04 §8).
    Post: PreparedAudio invariants; `audio` is not modified; no NaN/Inf.
    Raises: SilentAudioError (message names audio.metadata.source_name);
            ValueError if the high-pass precondition is violated."""

def to_mono(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]: ...        # (n,ch) -> (n,), new array
def resample(x: npt.NDArray[np.float32], source_rate: int, target_rate: int) -> npt.NDArray[np.float32]: ...
    # returns x itself when source_rate == target_rate
def peak_normalize(x: npt.NDArray[np.float32], min_peak: float, *,
                   source_name: str = "<memory>") -> tuple[npt.NDArray[np.float32], float]: ...
    # returns (normalised, scale_factor); raises SilentAudioError naming source_name
```

### 4.3 `signal_processing/stft.py`

```python
def compute_stft_magnitude(x: npt.NDArray[np.float32], n_fft: int, hop_length: int, window: str) -> npt.NDArray[np.float32]:
    """|STFT|, shape (n_fft//2+1, n_frames), n_frames = 1 + (len(x) - n_fft)//hop. No padding. 05 §3.2–§3.4.
    Block-wise; result independent of block size. Raises: SignalTooShortError."""

def magnitude_to_db(mag: npt.NDArray[np.float32], epsilon: float) -> npt.NDArray[np.float32]:
    """20*log10(mag+eps) minus its maximum -> max == 0 exactly.  05 §3.5."""

def compute_spectrogram(prepared: PreparedAudio, config: FingerprintConfig) -> Spectrogram:
    """Composition of the two above plus axes."""
```

### 4.4 `signal_processing/peaks.py`

```python
def detect_peaks(spec: Spectrogram, config: FingerprintConfig) -> PeakSet:
    """05 §5. Post: PeakSet invariants; every peak has min_bin <= bin <= max_bin, magnitude > peak_floor_db;
    at most max_peaks_per_second per 1-s block; deterministic."""
```

Arrays are `int32`, `int32`, `float32` and read-only. With no in-band cell above the floor the result is an empty `PeakSet` (no exception). `config` must be the configuration `spec` was computed with.

### 4.5 `fingerprint/hashing.py`

```python
def pack_hash(f1: int, f2: int, dt: int, config: FingerprintConfig) -> int:
    """05 §7. Applies quantisation, checks ranges. Raises FingerprintError if a field is out of range."""

def unpack_hash(h: int, config: FingerprintConfig) -> tuple[int, int, int]:
    """Inverse of pack_hash on the *quantised* fields (f1_q, f2_q, dt_q)."""

def generate_landmarks(peaks: PeakSet, config: FingerprintConfig) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.int32]]:
    """05 §6. Returns (hashes, anchor_frames) sorted & unique by (anchor_frame, hash).
    Post: len <= fan_out * len(peaks); every dt within [target_dt_min_frames, target_dt_max_frames]."""
```

`pack_hash`/`unpack_hash` accept Python ints; a vectorised `pack_hashes(f1: NDArray, f2: NDArray, dt: NDArray, config) -> NDArray[np.uint32]` exists for the generator and must agree element-wise with `pack_hash` (test `T-FP-02`).

Details fixed in Phase 06:

- `pack_hash`, `unpack_hash`: a non-integer argument raises `TypeError` (they use `operator.index`; nothing is rounded). `unpack_hash` raises `FingerprintError` for `h < 0` or `h ≥ 2^(2F+D)`. The `FingerprintError` message is `hash field {field} = {value} is outside 0..{maximum} ({bits} bits)`, with `field` one of `f1`, `f2`, `dt` and `value` the *quantised* value.
- `pack_hashes`: accepts any integer dtype and returns a new `uint32` array of the same shape; a non-integer dtype raises `TypeError`, unequal shapes `ValueError`, an out-of-range field `FingerprintError` naming the first offending value.
- `generate_landmarks`: returns read-only arrays (§1); fewer than two peaks give empty `uint32`/`int32` arrays, not an error. Its output equals the [05](05_FINGERPRINT_ALGORITHM.md) §6.2 loop exactly (tested against a plain-Python copy of it).

### 4.6 `evaluation/synthetic.py` (test support, not a pipeline stage)

```python
def make_song(seed: int, duration_s: float, sample_rate: int) -> npt.NDArray[np.float32]:
    """08 §6.6. A new mono float32 array of shape (round(duration_s * sample_rate),), finite, peak 0.9.
    Equal arguments give bit-identical output; the same seed gives the same notes at every sample rate.
    Raises ValueError if duration_s is not finite and > 0, sample_rate < 1, or there would be no samples."""
```

Synthetic songs validate correctness and plumbing only; no claim about real music may rest on them ([08](08_TESTING_AND_EVALUATION.md) §1).

### 4.7 `evaluation/metrics.py` — index statistics (Phase 06)

```python
@dataclass(frozen=True, slots=True)
class PostingStats:
    n_rows: int                     # fingerprint rows
    n_distinct_hashes: int
    mean_postings: float            # n_rows / n_distinct_hashes
    p50_postings: int               # nearest rank (numpy "inverted_cdf"): a length that occurs
    p99_postings: int
    max_postings: int
    share_hashes_multi_song: float  # distinct hashes found in >= 2 songs / n_distinct_hashes

def posting_stats(hashes: npt.NDArray[np.integer], song_ids: npt.NDArray[np.integer]) -> PostingStats:
    """08 §4.3 statistics of a set of rows (one row = one landmark of one song). Independent of row order.
    Raises ValueError if the arrays are empty, not 1-d, of unequal length, or not integer."""
```

A pure function over arrays, so it needs no database: Phase 06 applies it to fingerprints built in memory, and evaluation code applies it to a library's rows from Phase 07 on. The two query-based statistics of [08](08_TESTING_AND_EVALUATION.md) §4.3 (`false_hits_per_query_hash`, `hit_precision`) need matching and come in Phase 10, with the accuracy metrics.

### 4.8 `evaluation/augment.py` — controlled degradations (Phase 09)

```python
NoiseKind = Literal["white", "pink"]

def add_noise(x: ArrayLike, snr_db: float, kind: NoiseKind, rng: np.random.Generator) -> NDArray[float32]:
    """08 §7. 10*log10(mean(x**2) / mean(noise**2)) == snr_db over the whole excerpt; not clipped.
    snr_db = +inf returns a copy. Raises ValueError: x not finite/non-empty/1-d, x silent, unknown kind, snr_db NaN or -inf."""
def apply_gain(x: ArrayLike, gain_db: float, clip: bool = False) -> NDArray[float32]:
    """x * 10**(gain_db/20); with clip, hard-clipped to [-1, 1]. Raises ValueError for bad x or non-finite gain."""
def crop(x: ArrayLike, sr: int, start_sample: int, length_s: float) -> NDArray[float32]:
    """Exactly round(length_s*sr) samples from start_sample. Raises ValueError if empty or not inside x.
    The caller chooses the start (e.g. seeded rng.integers), so one seed reproduces the excerpts."""
def bandpass(x: ArrayLike, sr: int, low_hz: float, high_hz: float) -> NDArray[float32]:
    """butter(4, [low, high], 'bandpass', output='sos') applied with sosfiltfilt (zero phase).
    Raises ValueError unless 0 < low_hz < high_hz < sr/2, or if x is too short for the edge padding."""
def reencode_mp3(x: ArrayLike, sr: int, bitrate_kbps: int) -> NDArray[float32]:
    """ffmpeg (argument list, no shell, FFMPEG_TIMEOUT_S) encodes with LAME at a constant bitrate and decodes to
    mono float32 at sr, in a private temporary folder. Keeps the codec's delay/padding (length may differ).
    Raises ValueError (bad input), FileNotFoundError (no ffmpeg), RuntimeError (ffmpeg failed), TimeoutExpired."""
# Phase 10:
def reverb_impulse_response(sr: int, rt60_s: float, rng: np.random.Generator) -> NDArray[float64]:
    """White noise times 10**(-3 t / rt60_s): level falls 60 dB in rt60_s. round(rt60_s*sr) samples, unit energy,
    no separate direct path. Raises ValueError for a bad sr, or rt60_s not finite or giving no samples."""
def reverb(x: ArrayLike, sr: int, rt60_s: float, rng: np.random.Generator) -> NDArray[float32]:
    """fftconvolve(x, reverb_impulse_response(...)) cut to len(x). Raises ValueError (bad x, sr or rt60_s)."""
def speed_change(x: ArrayLike, factor: float) -> NDArray[float32]:
    """Play factor times faster (tempo and pitch): resample_poly by the nearest fraction with denominator <=
    SPEED_MAX_DENOMINATOR (1000), same sample rate; ceil(len(x)/factor) samples. factor == 1 returns a copy.
    Raises ValueError for bad x, or factor not finite and > 0 (or below 1/2000)."""
```

Every function takes a mono 1-D signal, computes in `float64`, and returns a **new** `float32` array; inputs are never modified, and all randomness comes from the `rng` passed in. `reencode_mp3` is the only function with I/O. Phase 10 added `reverb` (EV-05, T-EV-19) and `speed_change` (EV-07, T-EV-13).

### 4.9 `evaluation/dataset.py` — manifest, split, queries (Phase 10)

```python
Pool = Literal["dev", "test"];  Role = Literal["library", "unknown"]
MANIFEST_COLUMNS = ("track_id", "source", "source_url", "title", "artist", "license", "license_url",
                    "duration_s", "sha256", "pool", "role", "file", "genre")     # 08 §6.2
SPLIT_SEED = 42;  UNKNOWN_EVERY = 5;  MIN_QUERY_LEVEL_DBFS = -45.0;  MAX_REDRAWS = 10

@dataclass(frozen=True, slots=True)
class Track:            # one manifest row; fields = MANIFEST_COLUMNS, duration_s: float, pool: Pool, role: Role
    ...
@dataclass(frozen=True, slots=True)
class QuerySpec:        # track_id, length_s, index, start_sample, sample_rate, seed (augmentation seed)
    ...
@dataclass(frozen=True, slots=True)
class SkippedQuery:     # track_id, length_s, index, reason ("track shorter than excerpt" | "silent after re-draws")
    ...
@dataclass(frozen=True, slots=True)
class QueryPlan:        # queries: tuple[QuerySpec, ...] (lengths order, then index); skipped: tuple[SkippedQuery, ...]
    ...

def load_manifest(path) -> tuple[Track, ...]:
    """File order. Raises FileNotFoundError, or ValueError naming the line for: wrong columns (any order is fine),
    an empty field other than artist/genre (so an empty licence), a bad pool/role/duration/sha256, a file path that
    is absolute or leaves the data folder, a repeated track_id/sha256/file, or no rows."""
def write_manifest(path, tracks: Iterable[Track]) -> None:      # sorted by track_id
def file_sha256(path) -> str:
def verify_files(tracks: Sequence[Track], data_dir) -> None:
    """Raises ValueError listing (up to ten) missing files and SHA-256 mismatches."""
def split_tracks(tracks: Sequence[tuple[str, str]], seed: int = SPLIT_SEED) -> dict[str, tuple[Pool, Role]]:
    """(track_id, genre) pairs. Genres in sorted order, each genre's sorted ids shuffled by one seeded generator;
    walking that order, dev/test alternate (pools differ by <= 1) and every fifth track of a pool is unknown.
    Independent of input order. Raises ValueError for a repeated id or a bad seed."""
def make_queries(track_id: str, signal: ArrayLike, sample_rate: int, lengths: Sequence[float],
                 per_length: int, seed: int) -> QueryPlan:
    """08 §6.5. One generator per track, seeded by (seed, track id). Starts uniform in
    [0, n - round(length*sample_rate)]; an excerpt below MIN_QUERY_LEVEL_DBFS RMS is re-drawn up to MAX_REDRAWS
    times, then skipped. Raises ValueError for a bad signal, rate, lengths, count or seed."""
def queries_digest(queries: Iterable[QuerySpec]) -> str:      # SHA-256 of canonical JSON
```

### 4.10 `evaluation/metrics.py` — accuracy, latency, hit statistics (Phase 10)

```python
class Outcome(str, Enum): CORRECT_ACCEPT = "CA"; WRONG_ACCEPT = "WA"; MISS = "M"; FALSE_ACCEPT = "FA"; CORRECT_REJECT = "CR"

@dataclass(frozen=True, slots=True)
class QueryRecord:      # truth: int | None, status, best_song_id, candidate_ids, best_offset_frames,
    ...                 # true_offset_frames: float | None, best_votes, runner_up_votes, n_query_landmarks, timings_ms
def record_of(result: RecognitionResult, truth: int | None, true_offset_frames: float | None) -> QueryRecord:
def classify(record: QueryRecord) -> Outcome:                    # 08 §4.1; accepted means best is set
def wilson_interval(successes: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """95 % Wilson score interval; exactly 0 / 1 at k = 0 / k = n. Raises ValueError unless n >= 1, 0 <= k <= n."""
@dataclass(frozen=True, slots=True)
class Proportion:       # count, n, value, ci95
    ...
def proportion(count: int, n: int) -> Proportion | None:      # None when n == 0
@dataclass(frozen=True, slots=True)
class AccuracySummary:  # n_known, n_unknown, outcomes, top1, top5, recall, precision, false_accept_rate,
    ...                 # misidentification_rate, miss_rate (Proportion | None), offset_error_median/_p95 (frames)
def summarize(records: Iterable[QueryRecord]) -> AccuracySummary:   # 08 §4.2 definitions
@dataclass(frozen=True, slots=True)
class LatencySummary:   # n, median, p95, min, max (milliseconds)
    ...
def latency_summary(values_ms: Sequence[float]) -> LatencySummary:
    """Nearest-rank percentiles (a measured value). Raises ValueError: no values or a non-finite one."""
@dataclass(frozen=True, slots=True)
class HitCounts: ...    # truth_hits, other_hits, query_hashes  (one known query)
def hit_counts(hits: HashHits, truth: int, query_hashes: int) -> HitCounts:
@dataclass(frozen=True, slots=True)
class HitSummary: ...   # false_hits_per_query_hash, hit_precision (ratios of sums; None without data)
def hit_summary(counts: Iterable[HitCounts]) -> HitSummary:
```

### 4.11 `evaluation/benchmark.py` — timing and index parity (Phase 10)

```python
WARMUP_RUNS = 3;  TIMED_RUNS = 30                                              # 08 §8
def time_calls(call: Callable[[], object], *, warmup: int = WARMUP_RUNS, runs: int = TIMED_RUNS) -> LatencySummary:
def stage_latencies(timings: Sequence[Mapping[str, float]]) -> dict[str, LatencySummary]:
@dataclass(frozen=True, slots=True)
class ParityReport:     # n_queries, n_mismatched (must be 0), indexed_ms, linear_ms, speedup (median ratio)
    ...
def same_hits(first: HashHits, second: HashHits) -> bool:
def compare_lookups(indexed: HashIndex, linear: HashIndex, queries: Sequence[NDArray[int64]]) -> ParityReport:
def environment() -> dict[str, str | int | None]:
    """python, numpy, scipy, soundfile, sqlite, machine, os, implementation, cpu_count, memory_bytes. No host or
    user name; no CPU model (platform.processor() may start a process, 03 §11)."""
```

### 4.12 `evaluation/scenarios.py` and `python -m sonic_fingerprint.evaluation` (Phase 10)

```python
@dataclass(frozen=True, slots=True)
class Condition:   # name, length_s, augmentation ("none"|"noise"|"gain"|"mp3"|"bandpass"|"reverb"|"speed"), params
    ...
@dataclass(frozen=True, slots=True)
class Variant:     # label, overrides: tuple[(section, field, value), ...] on the baseline EngineConfig
    ...
@dataclass(frozen=True, slots=True)
class Scenario:    # id, title, conditions, unknown, variants (first = reference), threshold_grid, scale, note
    ...
SCENARIOS: dict[str, Scenario]          # EV-01…EV-08 (08 §5) and EXP-01…EXP-09 (05 §13)
def get_scenario(name: str) -> Scenario:                                     # ValueError lists the ids
def configure(base: EngineConfig, variant: Variant) -> EngineConfig:
def apply_condition(condition, excerpt, sr, rng) -> NDArray[float32]:
def build_library(tracks, data_dir, db_path, config, size: int | None = None) -> Library:
    """Registers through FingerprintGenerator + FingerprintRepository.add_song (rows kept for posting stats);
    unloadable or < min_reference_landmarks tracks go to Library.failed; size > len(tracks) adds labelled
    synthetic filler (make_song seeds from FILLER_SEED_BASE)."""
def run_scenario(scenario, tracks, data_dir, pool, base_config, *, seed=42, per_length=5, library_size=None,
                 max_unknown=None, sizes=SCALE_SIZES, keep_libraries=False, progress=None) -> dict[str, Any]:
    """Per variant (or per size for scale scenarios): build a library from the pool's library tracks in
    <data_dir>/work/ (deleted afterwards), query library and (if scenario.unknown) unknown tracks, summarise per
    condition and over all, add latency, the EXP-07 threshold grid and the lookup comparison where asked."""
def threshold_grid(records, strong_votes: int) -> list[dict]:   # min_votes × min_ratio, via matcher.decide
def accuracy_view(result) -> Any:   # result without timing keys and provenance (reproducibility check)
```

Command line (08 §8): `python -m sonic_fingerprint.evaluation run --manifest M --data-dir D --scenario ID --pool dev|test --out DIR [--config TOML] [--seed N] [--per-length N] [--library-size N] [--max-unknown N] [--sizes 10,100,…] [--keep-libraries]`, plus `verify --manifest M --data-dir D` and `scenarios`. `run` verifies every file of the pool first, refuses `--pool test` (exit 4) when `--out` already holds a test result for the same scenario, `fingerprint_config_id` and matching configuration (05 §13.2), and prints the path of the result file `<scenario>_<pool>_<UTC>_<gitsha>.json`. Exit codes: 0 ok, 1 unexpected, 2 usage, 3 dataset (manifest, files, unknown scenario), 4 refused, 5 configuration. Progress goes to stderr.

## 5. Protocols (`models.py` or `matching/protocols.py`)

```python
class HashIndex(Protocol):
    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits:
        """Return every stored row whose hash is in `hashes` (duplicates in the argument are ignored).
        Post: result arrays equal length, sorted by (hash, song_id, anchor_frame)."""

class SongCatalog(Protocol):
    def get_songs(self, song_ids: Sequence[int]) -> dict[int, Song]:
        """Missing ids are simply absent from the result (no exception)."""
```

Implementations: `FingerprintRepository` (SQLite), `InMemoryIndex` (`matching/matcher.py`; evaluation and tests; one array of rows sorted by `(hash, song_id, anchor_frame)`, returning exactly what the repository returns, T-MT-12), `LinearScanIndex` (`database/repository.py`; benchmark: SQLite `NOT INDEXED`, §7).

## 6. `FingerprintGenerator` (`fingerprint/generator.py`)

```python
class FingerprintGenerator:
    def __init__(self, config: FingerprintConfig, audio_config: AudioConfig) -> None: ...

    @property
    def config_id(self) -> str: ...

    def generate(self, audio: AudioData) -> Fingerprint:
        """preprocess -> spectrogram -> peaks -> landmarks.
        Pre: audio from load_audio. Post: Fingerprint invariants; config_id == self.config_id.
        An audio clip with too few peaks returns an EMPTY Fingerprint (len 0); it does not raise.
        Raises: SilentAudioError, SignalTooShortError."""

    def analyze(self, audio: AudioData) -> AnalysisArtifacts:
        """Same as generate but also returns the intermediates (for the explorer). Higher memory."""
```

Stateless apart from config: safe to reuse and call repeatedly.

## 7. `FingerprintRepository` (`database/repository.py`)

```python
class FingerprintRepository:                      # implements HashIndex and SongCatalog
    @classmethod
    def open(cls, path: str | os.PathLike[str], config: FingerprintConfig, library: LibraryConfig,
             *, create: bool = True) -> "FingerprintRepository":
        """Opens/creates the database. Applies migrations (06 §8) and the config guard (06 §3.1).
        Path ':memory:' gives a private in-memory database (always new; `create` is ignored).
        A missing file is created with its parent folders; with create=False it is a DatabaseError.
        The file is identified before anything is written: a file that is not a library, or a
        newer library, is never modified (06 §5, §8).
        Raises: SchemaVersionError, ConfigMismatchError, DatabaseError, DatabaseBusyError."""

    def close(self) -> None: ...
    def __enter__(self) -> "FingerprintRepository": ...
    def __exit__(self, *exc: object) -> None: ...

    # --- writes (each in one transaction) ---
    def add_song(self, *, title: str, artist: str, file_path: str | None, duration_s: float,
                 content_sha256: str, fingerprint: Fingerprint) -> Song:
        """Atomic. Pre: fingerprint.config_id == stored config id; len(fingerprint) > 0.
        Does not apply `on_duplicate`: Recognizer.register_song does (06 §7).
        Raises: ConfigMismatchError (fingerprint.config_id differs), ValueError (no landmarks),
        DuplicateSongError (sha256 exists), DatabaseError (a constraint, e.g. blank title),
        DatabaseBusyError. Nothing is stored when it raises."""
    def remove_song(self, song_id: int) -> None:
        """Cascades to fingerprints. Raises SongNotFoundError, DatabaseError, DatabaseBusyError."""
    def append_recognition_log(self, entry: RecognitionLogEntry) -> None: ...           # schema v2 (Phase 11)

    # --- reads ---
    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits: ...                    # HashIndex
    def get_songs(self, song_ids: Sequence[int]) -> dict[int, Song]: ...                # SongCatalog
    def get_song(self, song_id: int) -> Song: ...                                       # raises SongNotFoundError
    def find_by_sha256(self, content_sha256: str) -> Song | None: ...
    def list_songs(self) -> list[Song]: ...                                             # ordered by id
    def stats(self) -> LibraryStats: ...
    def recognition_history(self, limit: int = 100) -> list[RecognitionLogEntry]: ...   # schema v2
    def verify_integrity(self) -> IntegrityReport: ...                                  # 06 §10
    def lookup_linear(self, hashes: npt.NDArray[np.int64]) -> HashHits: ...             # benchmark baseline (NOT INDEXED)

class LinearScanIndex:                            # HashIndex for the EV-08 baseline
    def __init__(self, repository: FingerprintRepository) -> None: ...
    def lookup(self, hashes: npt.NDArray[np.int64]) -> HashHits: ...                    # = repository.lookup_linear

LOOKUP_SQL: str          # the exact statement lookup runs per chunk; T-DB-12 checks its query plan
LOOKUP_LINEAR_SQL: str   # the same statement with NOT INDEXED
BUSY_TIMEOUT_MS = 5000   # 06 §5
```

`lookup` / `lookup_linear` accept a 1-D array of **any integer dtype** (the matcher passes the fingerprint's `uint32` hashes); another dtype raises `TypeError`, another shape `ValueError`. Duplicates are ignored, and values outside `[0, 2**31)` match nothing (no stored row can hold them). The result arrays are new, read-only, C-contiguous `int64`. `get_songs` chunks its ids by `lookup_chunk_size`. Every `sqlite3` error leaves the repository as `DatabaseError`, or `DatabaseBusyError` when a lock was not released within `BUSY_TIMEOUT_MS`. `append_recognition_log` and `recognition_history` arrive with schema v2 in Phase 11.

Supporting types: `RecognitionLogEntry` (fields = columns of `recognition_log`, 06 §8), `IntegrityReport` (`ok: bool`, `checks: tuple[IntegrityCheck, ...]`; `IntegrityCheck(name: str, passed: bool, detail: str)`).

Invariants: `lookup` returns hashes sorted ascending; `lookup(h)` ⊆ stored rows; the `NOT INDEXED` and indexed variants return identical arrays.

## 8. `SongMatcher` (`matching/matcher.py`)

```python
class SongMatcher:
    def __init__(self, index: HashIndex, catalog: SongCatalog, config: MatchingConfig,
                 fingerprint_config: FingerprintConfig) -> None: ...      # fingerprint_config: hop/sr for seconds

    def identify(self, fingerprint: Fingerprint) -> RecognitionResult:
        """05 §9–§10.
        Pre: fingerprint.config_id == fingerprint_config.config_id (else ConfigMismatchError).
        Post: candidates sorted by (-votes, song_id), len <= top_k; best is None iff NO_MATCH;
        status consistent with thresholds; diagnostics.timings_ms has keys 'lookup' and 'voting'.
        An empty fingerprint returns NO_MATCH(reason='insufficient_landmarks'); it does not raise."""
```

Pure with respect to its inputs: no I/O beyond `index.lookup` and `catalog.get_songs`; deterministic.

Phase 08 details (owner-approved):

- **Confidence per candidate.** Only `best` of an accepted result carries a non-zero `confidence_score` (05 §10.3, computed from `v1` and `v2`); every other candidate, and every candidate of a `NO_MATCH`, has `0.0`.
- **Songs missing from the catalogue.** `catalog.get_songs` is asked for every voted song; a song it no longer returns (removed between lookup and voting) is dropped *before* the status rule and logged as a warning, so `best` always names a stored song.
- **Lookup always runs**, even for an empty fingerprint, so both timing keys are always present.
- The module also exposes its pure steps for tests and evaluation: `pair_hits`, `vote`, `vote_by_song`, `decide`, `confidence_score`, the `REASON_*` constants, and `InMemoryIndex` (§5).

## 9. `Recognizer` facade (`engine.py`)

```python
class Recognizer:
    def __init__(self, repository: FingerprintRepository, config: EngineConfig) -> None: ...

    @classmethod
    def open(cls, config: EngineConfig | None = None, *, db_path: str | os.PathLike[str] | None = None) -> "Recognizer":
        """Resolves config precedence (03 §7.3), opens the repository."""

    def register_song(self, source: str | os.PathLike[str] | BinaryIO, *, title: str, artist: str = "",
                      on_duplicate: Literal["error", "skip"] | None = None) -> Song:
        """Flow: 02 §3.1 (load -> duplicate check -> fingerprint -> landmark minimum -> one transaction).
        Raises: any AudioError, DuplicateSongError, InsufficientLandmarksError, ConfigMismatchError, DatabaseError."""

    def identify(self, source: str | os.PathLike[str] | BinaryIO) -> RecognitionResult:
        """load -> fingerprint -> match. Raises: any AudioError, ProcessingError, DatabaseError."""
    def identify_audio(self, audio: AudioData) -> RecognitionResult: ...
    # Phase 11 adds keyword-only `log: bool = False` to both (appends to recognition_log, schema v2); additive (§12).
    @property
    def config(self) -> EngineConfig: ...      # the resolved configuration (Phase 08, additive)

    def analyze(self, source: str | os.PathLike[str] | BinaryIO) -> AnalysisArtifacts: ...   # explorer
    def list_songs(self) -> list[Song]: ...
    def remove_song(self, song_id: int) -> None: ...
    def stats(self) -> LibraryStats: ...
    def verify(self) -> IntegrityReport: ...
    def close(self) -> None: ...
    def __enter__(self) -> "Recognizer": ...
    def __exit__(self, *exc: object) -> None: ...
```

`RecognitionResult.diagnostics.timings_ms` keys (milliseconds, wall clock via `time.perf_counter`): `load`, `preprocess`, `stft`, `peaks`, `hashing`, `lookup`, `voting`, `total`. Stages the call did not run are absent (e.g. `identify_audio` has no `load`). The generator's four stage times come from `AnalysisArtifacts.timings_ms`, the matcher's two from its own diagnostics; `total` spans the whole call.

`register_song` details (Phase 08): `on_duplicate=None` uses `config.library.on_duplicate`; the duplicate check (`find_by_sha256`) runs before fingerprinting, so a skipped or refused duplicate costs no analysis and writes nothing. `Song.file_path` is the absolute path of a path source and `None` for a file object. `InsufficientLandmarksError` names the file, the count and the minimum.

### 9.1 Public API (`sonic_fingerprint/__init__.py`)

`__version__`, `Recognizer`, `EngineConfig`, `AudioConfig`, `FingerprintConfig`, `MatchingConfig`, `LibraryConfig`, `RecognitionResult`, `MatchStatus`, `MatchCandidate`, `Song`, `Fingerprint`, `AudioData`, `load_audio`, `FingerprintGenerator`, `SonicFingerprintError` and the exception subclasses. Importing the package must be cheap and must not import matplotlib or streamlit.

Names whose modules import SciPy (from Phase 06: `FingerprintGenerator`) are exported **lazily** through a module-level `__getattr__` (PEP 562): `sonic_fingerprint.FingerprintGenerator` and `from sonic_fingerprint import FingerprintGenerator` work as usual, and the name is in `__all__` and `dir()`, but SciPy is imported on first access rather than by `import sonic_fingerprint` (measured: 115 ms import without SciPy, against about 585 ms with an eager import). An unknown attribute raises `AttributeError`.

## 10. CLI contract (`main.py`)

Entry points: `sonic-fingerprint` and `python -m sonic_fingerprint`. Global options: `--db PATH`, `--config PATH`, `--log-level LEVEL`, `--version`.

| Command | Behaviour | Output (stdout) | Exit codes |
|---|---|---|---|
| `register PATH --title T [--artist A] [--on-duplicate error\|skip]` | `Recognizer.register_song` | one line: `registered id=<id> "<title>" (<n> fingerprints, <dur>s)`; with `skip` and a duplicate: `skipped: already registered as id=<id> "<title>"` | 0 ok (also a skip); 2 usage (blank title); 3 audio error (also too few landmarks); 4 duplicate; 5 database/config error |
| `identify PATH [--json] [--top N]` | `Recognizer.identify`; `--top N` (N ≥ 1) sets `matching.top_k` for this run | human table, or JSON of `RecognitionResult` with `--json` | 0 = ran (even if `NO_MATCH`); 2 usage; 3 audio error; 5 database/config error |
| `list` | `list_songs` | table: id, title, artist, duration, fingerprints | 0 |
| `remove ID` | `remove_song` | `removed id=<id>` | 0; 6 not found |
| `stats` | `stats` | key: value lines | 0 |
| `verify` | `verify` | one line per check; summary | 0 all passed; 7 any failed |
| *(none)* | — | the help text | 0 |

Rules: errors → one line on **stderr** (`error: <message>`), never a traceback (unless `--log-level DEBUG`); stdout carries results only; `identify` exit code does **not** signal match/no-match (scripts read the output). JSON schema = `dataclasses.asdict` of `RecognitionResult` with enums as strings and arrays absent.

Exit-code mapping (Phase 08): `DuplicateSongError` → 4; `SongNotFoundError` → 6; any other `DatabaseError` (including `ConfigMismatchError`, `SchemaVersionError`, `DatabaseBusyError`) and `ConfigurationError` → 5; `AudioError`, `ProcessingError` and `FingerprintError` (the audio cannot be used, including `InsufficientLandmarksError`) → 3; argparse usage errors and an unknown `--log-level` → 2; anything else → **1**, printed as `error: unexpected <ExceptionType>: <message>`. At `--log-level DEBUG` the traceback is logged to stderr before the error line. The engine is imported only when a command runs, so `--help` and `--version` do not load SciPy.

Human output formats (Phase 08, owner-approved; stdout):

```text
$ sonic-fingerprint identify clip.wav
status: STRONG_MATCH (strong)
match: id=2 "Song 1" by Synth, offset 3.00s
confidence score: 1.00 (not a probability); votes 84 vs runner-up 0
rank  id  votes  unique  offset_s  title
1     2   84     84      3.00      Song 1
query: 5.0s; landmarks 224; hash hits 84; candidate songs 1; total 8 ms
```

A `NO_MATCH` prints `match: none` and no confidence line; the candidate table is printed whenever there are candidates. `list` prints the columns `id  title  artist  duration_s  fingerprints` (header only for an empty library). `stats` prints one `field: value` line per `LibraryStats` field, in field order (floats to one decimal). `verify` prints `<check>: ok (<detail>)` or `<check>: FAILED (<detail>)` per check, then `all <n> checks passed` or `<k> of <n> checks failed`.

## 11. Visualisation contract (`visualization/plots.py`)

All functions import matplotlib lazily and return the `Axes` they drew on. Given `ax=None`, they draw on a new `matplotlib.figure.Figure` created **without `pyplot`**, so no global figure state accumulates in a long-running process (the dashboard) and no GUI backend is needed. They never show or save a figure.

```python
def plot_waveform(audio: PreparedAudio | AudioData, ax: "Axes | None" = None) -> "Axes": ...
def plot_spectrogram(spec: Spectrogram, ax: "Axes | None" = None, *, db_range: float = 80.0) -> "Axes": ...
def plot_peaks(spec: Spectrogram, peaks: PeakSet, ax: "Axes | None" = None) -> "Axes":
    """Markers only: one per peak at (times_s[frame], frequencies_hz[bin]), so it can overlay
    plot_spectrogram on the same Axes. Sets the limits to the spectrogram image's extent."""
def plot_landmarks(spec: Spectrogram, peaks: PeakSet, fingerprint: Fingerprint, config: FingerprintConfig,
                   ax: "Axes | None" = None, *, max_landmarks: int = 200) -> "Axes":
    """Draws anchor→target segments reconstructed with unpack_hash + anchor_frames (no extra storage)."""
```

`plot_landmarks` rules (Phase 06): it first calls `plot_peaks` (so the peak markers and limits are set), then adds one `LineCollection`. A segment runs from `(times(anchor_frame), f1_q · freq_quant_bins)` to `(times(anchor_frame + dt_q · dt_quant_frames), f2_q · freq_quant_bins)`, with times and frequencies from the [05](05_FINGERPRINT_ALGORITHM.md) §3 formulas; with quantisation steps above 1 a segment starts at the lower edge of its quantisation cell. With more than `max_landmarks` landmarks it draws the evenly spaced subset `round(linspace(0, n − 1, max_landmarks))`, so the drawing spans the whole clip; `max_landmarks = 0` draws no segment. It raises `ValueError` if `max_landmarks < 0`, if `fingerprint.config_id != config.config_id`, or if the spectrogram's `(sample_rate, n_fft, hop_length)` differ from the configuration's.

## 12. Contract change process

1. Propose the change (what, why, which modules/tests are affected).
2. Update this document and any spec it touches (05, 06, …) in the same change.
3. Add an entry to [11](11_ARCHITECTURE_DECISIONS.md) §5 (change log) — and an ADR if it alters an Accepted decision.
4. Implement and update the tests that encode the old contract.
Adding an *optional* keyword argument with a default, or a new function, is not a breaking change; changing a type, shape, dtype, ordering guarantee, exception, or default is.
