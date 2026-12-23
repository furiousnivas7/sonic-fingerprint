# 02 — System Architecture

| | |
|---|---|
| **Document ID** | SF-02 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2026-12-23 |
| **Depends on** | [01](01_PROJECT_REQUIREMENTS.md), [03](03_TECHNICAL_SPECIFICATION.md) |
| **Defines** | Modules, responsibilities, dependency rules, data flow, error and concurrency model |

---

## 1. Architecture overview

Sonic Fingerprint is a layered, single-process Python library with thin interfaces on top. The recognition logic is a library; the CLI and the dashboard are two clients of one facade.

```
 ┌────────────────────────────────────────────────────────────────────────┐
 │ INTERFACE LAYER                                                        │
 │   main.py (CLI)                       app/streamlit_app.py (dashboard) │
 └───────────────────────────────┬────────────────────────────────────────┘
                                 │ calls only
 ┌───────────────────────────────▼────────────────────────────────────────┐
 │ FACADE            engine.py  ──  Recognizer                            │
 │   register_song · identify · identify_audio · list/remove · stats      │
 └──────┬──────────────────┬──────────────────────┬───────────────────────┘
        │                  │                      │
 ┌──────▼───────┐  ┌───────▼──────────────┐  ┌────▼─────────────────────┐
 │ AUDIO LAYER  │  │ FINGERPRINT LAYER    │  │ MATCHING LAYER           │
 │ loader       │  │ generator            │  │ matcher (SongMatcher)    │
 │ preprocessing│  │   ├─ signal_processing│ │   offset voting, ranking,│
 │              │  │   │   stft, peaks    │  │   decision               │
 │              │  │   └─ hashing         │  │                          │
 └──────────────┘  └──────────────────────┘  └────┬─────────────────────┘
                                                  │ depends on Protocols
 ┌────────────────────────────────────────────────▼─────────────────────┐
 │ STORAGE LAYER   database/repository.py  (SQLite)                      │
 │   implements HashIndex + SongCatalog; owns schema, migrations, txns   │
 └───────────────────────────────────────────────────────────────────────┘

 Cross-cutting (leaf modules, imported by everyone, import nothing internal
 except each other):  config.py · errors.py · models.py

 Side modules:  evaluation/ (harness, uses everything)  ·  visualization/
 (plots, uses models only)
```

### 1.1 Processing pipeline

```
 file/bytes
    │  audio.loader.load_audio               validate, decode          → AudioData        (n, ch) float32
    ▼
    │  audio.preprocessing.preprocess_audio  mono, resample, peak-norm → PreparedAudio    (n,) float32 @ 11 025 Hz
    ▼
    │  signal_processing.stft.compute_spectrogram   STFT, dB re max   → Spectrogram       (513, frames) float32
    ▼
    │  signal_processing.peaks.detect_peaks  local maxima, floor, cap → PeakSet           sparse (frame, bin, dB)
    ▼
    │  fingerprint.hashing.generate_landmarks  pair + pack            → Fingerprint       hashes + anchor frames
    ▼
 ┌──┴───────────────────────────────┐
 │ register: repository.add_song()  │   store (hash, song_id, anchor_frame)
 │ identify: matcher.identify()     │   lookup → offset vote → rank → decide → RecognitionResult
 └──────────────────────────────────┘
```

## 2. Module responsibilities

| Module | Responsibility (one sentence) | Why it exists | Imports (internal) | Must **not** import |
|---|---|---|---|---|
| `errors` | Defines the exception hierarchy. | One place to catch and translate failures. | — | everything |
| `config` | Typed, validated, immutable configuration; TOML/env loading. | No magic numbers; reproducible runs; `config_id`. | `errors` | all other modules |
| `models` | Immutable data types passed between stages. | Fixed contracts so modules built separately integrate. | `errors`, `config` | all processing modules |
| `audio.loader` | Validate and decode a file/stream into `AudioData`. | Isolates every file-format concern and every audio error. | `config`, `errors`, `models` | `signal_processing`, `fingerprint`, `database`, `matching` |
| `audio.preprocessing` | Canonicalise audio (mono, rate, level). | Makes recordings comparable. | `config`, `errors`, `models` | same as loader |
| `signal_processing.stft` | Waveform → spectrogram. | The time–frequency representation. | `config`, `errors`, `models` | `audio`, `database`, `matching` |
| `signal_processing.peaks` | Spectrogram → sparse peaks. | The sparse "constellation". | `config`, `models` | `audio`, `database`, `matching` |
| `fingerprint.hashing` | Pack/unpack hashes; pair peaks into landmarks. | The algorithmic core; pure functions. | `config`, `errors`, `models` | `database`, `matching`, `audio` |
| `fingerprint.generator` | Compose preprocess → STFT → peaks → hashing into `FingerprintGenerator`. | One call from audio to fingerprint; also exposes intermediates for the explorer. | `audio.preprocessing`, `signal_processing`, `fingerprint.hashing`, `config`, `models` | `database`, `matching` |
| `database.repository` | Persist songs and fingerprints; serve hash lookups. | The only module that knows SQL. | `config`, `errors`, `models`, `database.schema` | `audio`, `signal_processing`, `fingerprint` (it stores arrays; it does not create them) |
| `matching.matcher` | Offset voting, ranking, decision, diagnostics. | The recognition logic; testable against an in-memory index. | `config`, `errors`, `models` | `database` (depends on **Protocols**, not on the repository class), `audio`, `signal_processing` |
| `engine` | Wire the stages into `Recognizer`; time each stage; use the loader's content hash for duplicate detection. | One UI-independent entry point. | everything except `evaluation`, `visualization` | `streamlit`, `matplotlib` |
| `evaluation.*` | Datasets, augmentation, metrics, benchmarks. | Proof that it works. | anything except `main`, `app` | — |
| `visualization.plots` | Draw waveform/spectrogram/peaks/landmarks. | Explorer and docs figures. | `models`, `fingerprint.hashing` (for `unpack_hash`) | `database`, `matching`; imports `matplotlib` lazily |
| `main` | CLI parsing and output formatting. | Scriptable client. | `engine`, `config`, `errors`, `logging_utils` | processing modules directly |
| `app/streamlit_app.py` | Dashboard. Presentation and state only. | Interactive client. | `sonic_fingerprint` public API | — (and is never imported by the package) |

### 2.1 Dependency rules (enforced by review and by tests)

1. Arrows point **downward** in §1. A lower layer never imports a higher one.
2. `signal_processing`, `fingerprint`, and `matching` contain **no I/O** — no file, database, network, or `print`.
3. `matching` receives its data source through the `HashIndex` and `SongCatalog` Protocols ([07](07_API_AND_MODULE_CONTRACTS.md) §5). Tests substitute an in-memory index; the linear-scan benchmark substitutes a scanning index.
4. `database.repository` stores and returns NumPy arrays and plain integers. It does not compute fingerprints.
5. The `sonic_fingerprint` package never imports `streamlit`. Test `T-ARCH-01` imports every package module in a subprocess with `streamlit` made unimportable and asserts success.
6. Importing the package must not import `matplotlib` (`T-ARCH-02`).

## 3. Data flow

### 3.1 Registering a song

```
 Recognizer.register_song(path, title, artist)
   1. loader.load_audio(path)              → AudioData (+ content_sha256)       raises AudioError subclasses
   2. repository.find_by_sha256(sha256)    → exists? apply on_duplicate policy  raises DuplicateSongError
   3. generator.generate(audio)            → Fingerprint
   4. len(fingerprint) ≥ min_reference_landmarks?                               raises InsufficientLandmarksError
   5. repository.add_song(meta, fingerprint)    ONE transaction:
        INSERT songs → INSERT fingerprints (chunked executemany) → COMMIT
        any failure → ROLLBACK, nothing persisted                               raises DatabaseError
   6. return Song
```

### 3.2 Identifying a clip

```
 Recognizer.identify(path | audio)
   1. load → preprocess → STFT → peaks → hashes        (same generator as registration)
   2. matcher.identify(fingerprint)
        a. unique hashes → index.lookup()              → HashHits  (hash, song_id, ref_frame), sorted by hash
        b. pair each query landmark with its hits      → (song_id, offset = ref_frame − query_frame)
        c. per song: windowed offset histogram         → best offset + votes
        d. rank songs (votes ↓, song_id ↑)             → candidates
        e. decide status + confidence                  → RecognitionResult
   3. attach per-stage timings (ms)
   4. (dashboard only) append to recognition_log
```

### 3.3 Data types at each boundary

| Boundary | Type | Key invariants |
|---|---|---|
| loader → preprocessing | `AudioData` | `samples` is `float32`, shape `(n_samples, n_channels)`, finite, `n_samples ≥ 1`, `sample_rate > 0` |
| preprocessing → STFT | `PreparedAudio` | `samples` is 1-D `float32`, `max(|x|) == 1.0` (±1e-6), finite, rate equals `FingerprintConfig.sample_rate` |
| STFT → peaks | `Spectrogram` | `db` is `float32 (n_bins, n_frames)`, `max(db) == 0`, axes consistent with config |
| peaks → hashing | `PeakSet` | parallel 1-D arrays sorted by `(frame, bin)`, unique `(frame, bin)` |
| hashing → database/matcher | `Fingerprint` | `hashes` `uint32`, `anchor_frames` `int32`, equal length, sorted by `(anchor_frame, hash)`, every hash `< 2**31` |
| database → matcher | `HashHits` | three equal-length `int64` arrays, **sorted by hash** |
| matcher → client | `RecognitionResult` | immutable; candidates sorted; status consistent with thresholds |

Exact definitions: [07](07_API_AND_MODULE_CONTRACTS.md) §3.

## 4. Database interaction

- One `FingerprintRepository` instance owns one `sqlite3.Connection` (opened with `foreign_keys=ON`, WAL journal for file databases).
- Writes happen only in `add_song`, `remove_song`, `append_recognition_log`, and migrations — each inside an explicit transaction.
- Reads on the hot path: `lookup(hashes)` (indexed, chunked) and `get_songs(ids)`.
- The repository checks, at open, the schema version and the stored `FingerprintConfig` (via `config_id`). Mismatch ⇒ `ConfigMismatchError` / `SchemaVersionError`.
- Details: [06](06_DATABASE_DESIGN.md).

## 5. Interface layer

| Client | Responsibility | Not responsible for |
|---|---|---|
| **CLI** (`main.py`) | Parse arguments, build `EngineConfig`, call `Recognizer`, format results, map exceptions to exit codes. | Any signal processing or SQL. |
| **Dashboard** (`app/streamlit_app.py`) | Four sections ([01](01_PROJECT_REQUIREMENTS.md) FR-20); upload handling; display; session state. Uses `Recognizer` and `visualization.plots`. | Any algorithm. A Streamlit-specific bug must never require changing `sonic_fingerprint`. |

Both are thin: if logic is needed by both, it belongs in `engine.py`.

## 6. Error-handling architecture

```
 raised in                         translated at                caught/reported by
 ─────────────────────────────────────────────────────────────────────────────────
 soundfile.LibsndfileError   →  audio.loader  →  AudioError subclasses ─┐
 sqlite3.Error               →  repository    →  DatabaseError subclasses├─► CLI: stderr line + exit code
 invalid parameters          →  config        →  ConfigurationError     ┤    Dashboard: st.error(...)
 too few peaks/landmarks     →  engine        →  InsufficientLandmarks  ┘    Tests: pytest.raises
 programming errors (TypeError, AssertionError, …) are NOT translated: they propagate with a traceback.
```

Rules: validate at the boundary (loader, config, repository); inside the pipeline, trust the typed invariants of §3.3 and use explicit checks (not `assert`) only where a violation would otherwise corrupt data silently. Hierarchy and message templates: [07](07_API_AND_MODULE_CONTRACTS.md) §2.

**"Unknown audio" is not an error.** A clip that matches nothing returns a normal `RecognitionResult` with `status=NO_MATCH`. A clip that cannot be fingerprinted (too few peaks) also returns `NO_MATCH` with `diagnostics.reason="insufficient_landmarks"`; only *registration* raises `InsufficientLandmarksError`.

## 7. Concurrency and state

- Single process, synchronous. No threads or async in the library.
- SQLite permits many readers and one writer. Each dashboard session and each CLI invocation opens its own connection; the dashboard creates its `Recognizer` per session (`check_same_thread=True`; never share a connection across Streamlit threads).
- All pipeline objects are immutable; `FingerprintGenerator` and `SongMatcher` hold only configuration and are safe to reuse.

## 8. Extensibility points

| Change | Where | Impact |
|---|---|---|
| Different peak picker or hash layout | `signal_processing.peaks` / `fingerprint.hashing` | Changes `config_id`; existing libraries must be re-registered. |
| Different store (e.g., LMDB, in-memory) | Implement `HashIndex` + `SongCatalog` | `matching` unchanged. |
| New client (REST, desktop) | Call `Recognizer` | No library change. |
| New augmentation | `evaluation.augment` | Evaluation only. |

## 9. Quality attributes → design decisions

| Attribute | Decision |
|---|---|
| Testability | Pure functions for DSP; Protocol-based index; synthetic audio generator. |
| Determinism | Explicit ordering and tie-break rules ([05](05_FINGERPRINT_ALGORITHM.md) §5.4); seeded RNGs only. |
| Performance | NumPy-vectorised peak/hash/vote code; covering index; chunked lookups; block-wise STFT. |
| Integrity | Single-transaction registration; FK cascade; config check at open. |
| Reproducibility | Config is data; `config_id` stored with the library; result files record versions. |
