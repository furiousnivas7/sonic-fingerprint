# 11 — Architecture Decisions

| | |
|---|---|
| **Document ID** | SF-11 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | all other documents |
| **Defines** | Decisions taken, alternatives rejected, decisions still open, and the change log |

---

## 1. Purpose and process

An **Architecture Decision Record (ADR)** records a choice that is costly to reverse, *why* it was made, and what was rejected. Statuses:

| Status | Meaning |
|---|---|
| **Accepted** | Decided; implement as written. Change only by a new ADR that supersedes it. |
| **Proposed** | A candidate backed by reasoning but awaiting evidence (an experiment) or owner approval. Implement it as the default; expect it may change. |
| **Superseded** | Replaced by a later ADR (kept for history). |

**When to write one:** a new runtime dependency; a change to a module boundary, data type, schema, or algorithm shape; closing an experiment (EXP-xx) in a way that changes a parameter default; any deviation from a spec. **Process:** draft the ADR → owner approves → update the affected spec documents in the same change ([07](07_API_AND_MODULE_CONTRACTS.md) §12) → add a line to the change log (§5).

## 2. Decision summary

| Area | Decision | Status | ADR |
|---|---|---|---|
| Recognition approach | Landmark-based fingerprinting (Wang 2003) | Accepted | 001 |
| Technique family | Traditional DSP; no deep learning in v0.1 | Accepted | 002 |
| Fingerprinting code | Our own implementation; NumPy/SciPy primitives only | Accepted | 003 |
| Audio processing | STFT, own NumPy implementation, validated against SciPy | Accepted | 004 |
| DSP parameters | 8 000 Hz, 1024/128, 11×21 peaks at −60 dB, cap 15/s, fan-out 5, Δ step 2, high-pass 100 Hz, offset tolerance 2 | Accepted (Phase 10b) | 005 |
| Hash | Bit-packed `(f1, f2, Δ)`, 25 bits, injective | Accepted | 006 |
| Time unit | Integer frame indices | Accepted | 007 |
| Database | SQLite, covering index on hash, rowid tables | Accepted | 008 |
| Matching | Hash lookup + windowed time-offset voting | Accepted | 009 |
| Result semantics | Status + *uncalibrated* confidence score | Accepted | 010 |
| Decision thresholds | `min_votes=20`, `strong_votes=50`, `min_ratio=2.0` (calibrated on real music) | Accepted (Phase 10b) | 011 |
| Code structure | Functions for stateless stages; classes where state exists; Protocol-based index | Accepted | 012 |
| Configuration | Frozen dataclasses; `config_id` stored in DB; mismatch refused | Accepted | 013 |
| Packaging | Python ≥ 3.11, `src/` layout, optional extras | Accepted | 014 |
| UI | Streamlit, thin, outside the package | Accepted | 015 |
| MP3 | libsndfile via SoundFile; no FFmpeg dependency | Accepted | 016 |
| Evaluation data | Licensed/owned audio only; manifests committed; seeded pool splits | Accepted | 017 |
| Schema evolution | `PRAGMA user_version` + ordered SQL migrations | Accepted | 018 |
| Documentation layout | Numbered spec documents are canonical; no duplicates | Accepted | 019 |
| Determinism | Explicit ordering and tie-break rules | Accepted | 020 |
| Environment | venv, data, and database outside iCloud-managed folders | Accepted | 021 |

## 3. Decision records

### ADR-001 — Landmark-based fingerprinting
- **Status:** Accepted.
- **Context:** We need identification that tolerates noise, volume change, and arbitrary excerpt position, with lookup (not scan) cost.
- **Decision:** Constellation of spectral peaks → anchor/target landmark hashes → inverted index → time-offset voting (Wang, ISMIR 2003).
- **Alternatives:** Whole-signal cross-correlation (O(n·m), fragile to noise); chroma/MFCC sequence alignment (less discriminative, heavier matching); learned embeddings (ADR-002).
- **Consequences:** Robust to additive noise and gain; **not** invariant to tempo/pitch change (documented, EV-07); hashes are tied to the STFT grid, so parameters are fingerprint-affecting.

### ADR-002 — Traditional DSP first; no deep learning
- **Status:** Accepted.
- **Context:** Project goals include learning DSP and information retrieval and being able to explain every part.
- **Decision:** No neural networks in v0.1.0.
- **Alternatives:** CNN embeddings; neural fingerprints.
- **Consequences:** Fully explainable and CPU-only; limited invariances; a learned approach would be a separate future project.

### ADR-003 — Own implementation
- **Status:** Accepted.
- **Context:** The learning value is in the algorithm.
- **Decision:** Implement fingerprinting ourselves. NumPy/SciPy are used for primitives (FFT, polyphase resampling, max filter); SciPy's `stft` serves only as a test oracle.
- **Alternatives:** Existing audio-fingerprinting libraries.
- **Consequences:** More work and more risk, intentionally.

### ADR-004 — Own NumPy STFT, validated against SciPy
- **Status:** Accepted.
- **Context:** The blueprint lists windowing, framing, FFT, magnitude, and log-spectrogram as things to implement; SciPy's `stft` pads and scales in ways that obscure the frame/time conventions we rely on.
- **Decision:** Implement framing and the FFT call ourselves with fixed semantics (no padding, periodic Hann, block-wise), and test against `scipy.signal.stft` and a naive DFT.
- **Alternatives:** Use `scipy.signal.stft`/`ShortTimeFFT` directly.
- **Consequences:** Exact control of time axes and memory; small additional test burden.

### ADR-005 — Candidate DSP parameters, experiment-gated
- **Status:** Accepted 2027-01-02 (Phase 10b; frozen values chosen by the owner).
- **Context:** The values in [05](05_FINGERPRINT_ALGORITHM.md) §12 are reasoned starting points, not measured optima.
- **Decision:** Ship them as defaults; each is changed only by closing its experiment (EXP-01…08) with a result file and an update to this ADR. OAT sweeps plus one joint confirmation on the dev split; frozen before the single test-split run.
- **Outcome (Phase 10b, dev pool, 500 songs of real music):** EXP-01…06 and EXP-08 ran one at a time from the candidate baseline (mean top-1 99.01 %); none produced a false accept (0 / 1 860). The joint step compared three sets because the decision rule does not define a tie ([05](05_FINGERPRINT_ALGORITHM.md) §13 item 5): all three beat the best single change (99.63 %). The owner chose set A, the best value of every experiment read literally: `sample_rate` 8 000 (with `peak_max_hz` 3 600), `hop_length` 128, neighbourhood 11 × 21, `peak_floor_db` −60, `max_peaks_per_second` 15, `dt_quant_frames` 2, `highpass_hz` 100, `offset_tolerance_frames` 2. Mean top-1 99.91 % (99.96 / 99.96 / 99.80 %), 0.84× the baseline's database rows, median query 33 ms; `config_id` `7d743e440aca77dc`. Set B (four changes, 99.75 %, 0.83×, 20 ms) was within noise of A; A was preferred for its larger vote margin on true matches. Unchanged: `n_fft`, `fan_out`, `target_dt_max_frames`, `freq_quant_bins`; not varied: `peak_min_hz`, `target_dt_min_frames`; not run: whitening, the ±frequency pairing window. Evidence and result files: [05](05_FINGERPRINT_ALGORITHM.md) §12.1.
- **Alternatives:** Tune interactively; copy values from other implementations; set B (cheaper, fewer changes).
- **Consequences:** Changing a fingerprint-affecting parameter changes `config_id` and requires re-registering libraries; libraries built before the freeze are refused under the new defaults. The worked examples of [04](04_AUDIO_PROCESSING_SPEC.md) and [05](05_FINGERPRINT_ALGORITHM.md) and the unit tests of the stages keep the candidate values (`tests/candidate_config.py`), so they do not move when a default is retuned. Nine values picked on one 500-song pool may fit that pool's noise; the single test-split run is the check.

### ADR-006 — Bit-packed hash, 25 bits
- **Status:** Accepted.
- **Context:** Need compact, indexable, inspectable hashes.
- **Decision:** `h = f1<<(F+D) | f2<<D | Δ` with `F=9`, `D=7`; constraint `2F+D ≤ 31`. See [05](05_FINGERPRINT_ALGORITHM.md) §7.
- **Alternatives:** SHA-1/truncated digests (opaque, larger, no benefit); 64-bit packing (larger index, unnecessary now).
- **Consequences:** Injective and reversible (explorer reconstructs landmarks); 33.5 M possible values, heavily non-uniform → posting-list lengths must be measured.

### ADR-007 — Integer frame indices as the time unit
- **Status:** Accepted.
- **Decision:** All stored and matched times are integer STFT frame indices; seconds are derived for display. Database column is `anchor_frame`.
- **Alternatives:** Seconds (floats) with quantisation at match time.
- **Consequences:** Exact offset arithmetic and histogramming; the stored time depends on `hop_length`/`sample_rate` (covered by `config_id`).

### ADR-008 — SQLite, covering index, rowid tables
- **Status:** Accepted.
- **Decision:** SQLite via `sqlite3`; tables `songs`, `fingerprints`, `meta` (+ `recognition_log` in v2); covering index `(hash, song_id, anchor_frame)` plus an index on `song_id`; explicit transactions; WAL. See [06](06_DATABASE_DESIGN.md).
- **Deviations from the blueprint:** `anchor_time` → `anchor_frame`; added `content_sha256`, `n_fingerprints`, `created_at`, `meta`; `duration` → `duration_s`.
- **Alternatives:** `WITHOUT ROWID` PK `(hash, song_id, anchor_frame)` (smaller, but drops `id` and complicates the linear-scan baseline — OD-03); LMDB/RocksDB; in-memory dicts persisted with pickle (unsafe, unscalable).
- **Consequences:** Storage ≈ 55 B/row (to be measured); two indexes to maintain; simple tooling.

### ADR-009 — Offset voting with a tolerance window
- **Status:** Accepted; tolerance `w = 2` frames (EXP-06 and the joint run, ADR-005).
- **Decision:** For each song, the vote is the maximum number of pairs whose offsets fall in a window of `2w+1` consecutive frames; offset estimate = mode in the window ([05](05_FINGERPRINT_ALGORITHM.md) §9).
- **Alternatives:** Exact-offset histogram (loses matches to ±1-frame jitter); kernel-density or RANSAC fits (heavier, unnecessary).
- **Consequences:** Resilient to sub-hop misalignment; slightly higher chance-vote level than `w = 0`.

### ADR-010 — Status plus uncalibrated confidence
- **Status:** Accepted.
- **Decision:** Results carry a three-valued `status` and a heuristic `confidence_score ∈ [0,1]` that is **never** called a probability. `best` is `None` for `NO_MATCH`.
- **Alternatives:** Report vote count only; claim a probability from a logistic model (not validated).
- **Consequences:** Honest semantics; calibration may be added later only if validated on held-out data ([05](05_FINGERPRINT_ALGORITHM.md) §10.3).

### ADR-011 — Decision thresholds are candidates
- **Status:** Accepted 2027-01-02 (owner); the candidate values are kept after calibration.
- **Context:** On a 100-song *synthetic* library, unknown 5 s clips reached best-song votes up to 16 (median 8, p95 12); the chance tail grows with library size.
- **Decision:** Start at `min_votes=20`, `strong_votes=50`, `min_ratio=2.0`; calibrate on the real dev split from a target false-accept rate (EXP-07); freeze before the test split.
- **Outcome (EXP-07, dev pool, frozen fingerprint configuration `7d743e440aca77dc`, 1 860 unknown clips):** at 20 / 50 / 2.0 the false-accept rate is 0 at library sizes 100, 250 and 500 (95 % upper bound 0.21 %; AC-05 asks for ≤ 1 %), with recall 99.67 %, 99.79 % and 99.67 %. The lowest `min_votes` with no false accept at ratio 2.0 is 12, 12 and 10; at ratio 1.25 it is 12, 15 and 15. The thresholds are kept: no unknown clip was accepted at 15 votes at any tested ratio, so they sit at least 6 votes above every observed chance acceptance, the chance tail grows with library size ([05](05_FINGERPRINT_ALGORITHM.md) §11), and lowering `min_votes` to 12 would gain at most 0.13 points of recall. `strong_votes` cannot move recall or false accepts; 96.6–97.5 % of correct answers are `STRONG_MATCH` at 50, and it lies well above the chance tail. Evidence: [05](05_FINGERPRINT_ALGORITHM.md) §12.1.
- **Alternatives:** Fixed "reasonable" numbers; thresholds relative to query landmark count.
- **Consequences:** Absolute thresholds penalise short clips and depend on library size — documented.

### ADR-012 — Functions for stateless stages, classes where state exists
- **Status:** Accepted.
- **Context:** The blueprint sketches `AudioLoader`, `AudioPreprocessor`, `FingerprintGenerator`, `SongMatcher` classes as *illustrative*.
- **Decision:** Pure functions for loader, preprocessing, STFT, peaks, hashing; classes for `FingerprintGenerator` (holds config), `FingerprintRepository` (owns a connection), `SongMatcher` (holds index + config), and the `Recognizer` facade. Two Protocols (`HashIndex`, `SongCatalog`) decouple matching from SQLite.
- **Alternatives:** Class per stage (ceremony without state); no Protocols (matching would import the database).
- **Consequences:** Less boilerplate; matcher is unit-testable against an in-memory index; a linear-scan index drops in for the benchmark.

### ADR-013 — Immutable config with a stored identity
- **Status:** Accepted.
- **Decision:** Frozen dataclasses; `FingerprintConfig.config_id` (16 hex of SHA-256 of canonical JSON) stored in `meta` and in every `Fingerprint`; mismatch raises `ConfigMismatchError`.
- **Alternatives:** Trust the user to keep parameters consistent.
- **Consequences:** Impossible to silently query a library with incompatible parameters; changing parameters means re-registering (rebuild tooling is OD-05).

### ADR-014 — Python ≥ 3.11, src layout, extras
- **Status:** Accepted.
- **Decision:** `requires-python >= 3.11` (for `tomllib`); `src/` layout; extras `viz`, `ui`, `dev`; core = NumPy + SciPy + SoundFile. Venv at `~/.venvs/sonic-fingerprint` (ADR-021).
- **Alternatives:** Python 3.10 (the machine default; lacks `tomllib`); one flat requirements file.
- **Consequences:** Must call `python3.12` explicitly on this machine.

### ADR-015 — Streamlit as a thin client outside the package
- **Status:** Accepted.
- **Decision:** `app/streamlit_app.py` uses only the public API; the package never imports Streamlit (`T-ARCH-01`).
- **Alternatives:** Flask/FastAPI + JS (more work, not needed); Tkinter.
- **Consequences:** UI bugs cannot force engine changes; the engine stays scriptable.

### ADR-016 — MP3 via libsndfile, no FFmpeg dependency
- **Status:** Accepted.
- **Context:** Verified at design time: `soundfile 0.14.0` (libsndfile 1.2.2) lists `MP3` in `available_formats()` and decoded an ffmpeg-made MP3.
- **Decision:** Decode WAV/FLAC/OGG/MP3 only through SoundFile; fail with an upgrade hint if MP3 is unavailable. FFmpeg is optional and used only by tests/evaluation to re-encode audio.
- **Alternatives:** FFmpeg subprocess fallback (extra dependency, security surface); `pydub`/`audioread`.
- **Consequences:** One decoding path to test; MP3 needs libsndfile ≥ 1.1.0.

### ADR-017 — Evaluation data policy
- **Status:** Accepted.
- **Decision:** Only owned/public-domain/licensed audio; per-track licence in a committed manifest; audio never committed; seeded track-level dev/test pools (50/50), each split 80 % library / 20 % unknown; the test pool is evaluated once after freezing parameters ([08](08_TESTING_AND_EVALUATION.md) §6).
- **Alternatives:** Using convenient commercial music (not permitted); random query-level splits (leak tracks between tuning and test).
- **Consequences:** Dataset assembly is real work (OD-07); results are defensible.

### ADR-018 — Schema versioning
- **Status:** Accepted.
- **Decision:** `PRAGMA user_version` + ordered forward-only SQL scripts, each applied in a transaction; backup before migrating a file database; refuse databases newer than the code ([06](06_DATABASE_DESIGN.md) §8).
- **Alternatives:** Alembic (heavy dependency); ad-hoc `ALTER TABLE` at startup.
- **Consequences:** Phase 11's `recognition_log` is the first real migration.

### ADR-019 — Documentation layout
- **Status:** Accepted.
- **Context:** The blueprint's Phase 13 lists `docs/architecture.md`, `signal-processing.md`, `fingerprint-algorithm.md`, `database-design.md`, `evaluation.md`, `limitations.md`; the documentation pack provides numbered specifications that cover the same ground.
- **Decision:** The numbered specs are the canonical, living documentation (kept in sync with the code through Phase 13). They are **not** duplicated under other names. Phase 13 adds only what does not exist: `docs/limitations.md`, `docs/evaluation-results.md`, plus root `CHANGELOG.md` and `CONTRIBUTING.md`.
- **Alternatives:** Duplicate/rename (two sources of truth that drift).
- **Consequences:** The README links to the numbered docs.

### ADR-020 — Determinism rules
- **Status:** Accepted.
- **Decision:** The ordering and tie-breaking table in [05](05_FINGERPRINT_ALGORITHM.md) §5.4; engine contains no randomness; evaluation randomness is seeded and recorded.
- **Consequences:** Bit-exact repeatability on one machine; cross-platform agreement measured, not promised (OD-06).

### ADR-021 — Environment outside iCloud-managed folders
- **Status:** Accepted.
- **Context:** The repo lives in iCloud-synchronised `~/Documents`. During specification the disk filled and macOS evicted repository files (including `LICENSE`) to cloud-only placeholders that could not be read.
- **Decision:** Virtual environment, library databases, datasets, and result directories live outside iCloud-managed folders ([03](03_TECHNICAL_SPECIFICATION.md) §6.4). Moving the repository itself is the owner's call (OD-09). Commit early and often. *Update 2026-12-24:* the repository moved to `~/dev/sonic-fingerprint` (OD-09 resolved).
- **Alternatives:** `.venv` in the repo (thousands of synced files; breaks when evicted); relying on iCloud for versioning.
- **Consequences:** Slightly longer setup; protects the database from sync/eviction.

## 4. Open decisions and pending experiments

| ID | Question | Default until decided | Decide by | Owner/evidence |
|---|---|---|---|---|
| OD-01 | Live microphone capture in the dashboard (`st.audio_input`)? | Out of scope; upload only | Start of Phase 11 | Owner |
| OD-02 | Peak-selection refinements: pre-filter, spectral whitening, per-region normalisation | **Partly resolved 2027-01-02:** a 100 Hz high-pass is applied (EXP-08, ADR-005); whitening and per-region normalisation were not implemented or tested | Level 3 | EXP-03, EXP-08 |
| OD-03 | `WITHOUT ROWID` / more compact storage | Rowid tables | Phase 12 | Measured size and speed |
| OD-04 | Stop-listing or capping over-popular hashes | None | Phase 12 / Level 3 | Posting-list statistics (EV-08) |
| OD-05 | Near-duplicate detection at registration; rebuild/re-fingerprint command | Not provided; re-register | Level 3 | Owner |
| OD-06 | Cross-platform fingerprint reproducibility target | Measure and report only | Phase 12 | Mac vs Linux comparison |
| OD-07 | Evaluation data sources and licences | **Resolved 2027-01-01: Jamendo** (owner). Creative-Commons tracks whose artists allow downloads, one per artist, spread over Jamendo's genre tags; each track's licence URL from the API is recorded in the manifest. Fetched by `experiments/fetch_jamendo.py` with the owner's client id (environment variable, never stored); audio outside the repository. Alternatives considered: Internet Archive netlabels (less consistent licence and genre data), the owner's recordings (an optional add-on); the FMA dataset host did not resolve when checked | Done (data assembled in Phase 10b) | Owner |
| OD-08 | Verify dependency lower bounds; Streamlit minimum version | Bounds in [03](03_TECHNICAL_SPECIFICATION.md) §3.1. **Phase 01 (partial):** lowest versions install and the Phase 01 suite passes on Python 3.11; scipy bound raised to `>=1.11.1` (1.11.0 is yanked). **Phase 02:** soundfile 0.12.1 (libsndfile 1.2.0) passes the full suite, including MP3 and file-object input. **Phase 03:** scipy 1.11.1 (`resample_poly`, `butter`, `sosfiltfilt`) passes the full suite, with the same measured filter attenuation as scipy 1.18.1. **Phase 04:** numpy 1.26.0 FFT and matplotlib 3.8.0 pass the full suite; spectrograms are bit-identical to numpy 2.5.5. **Phase 05:** scipy 1.11.1 `maximum_filter` passes the full suite; synthetic songs and peak sets are bit-identical to numpy 2.5.5 / scipy 1.18.1. **Phase 06:** the full suite passes at the lowest versions; fingerprints are bit-identical across numpy 1.26.0 and 2.5.5, and archives written by either decode exactly in the other. **Phase 07:** the full suite passes at the lowest versions; `sqlite3` was exercised only with SQLite 3.55.0 (03 §3.1). Each phase that first uses a library function re-runs its tests at the lowest versions. | Phase 12 (final) | Lowest-version test run per phase |
| OD-09 | Move the repository out of iCloud-synced `~/Documents`? | **Resolved 2026-12-24: moved** to `~/dev/sonic-fingerprint` after iCloud evicted the git object store and pushes failed ([03](03_TECHNICAL_SPECIFICATION.md) §6.4) | Done | Owner |

| Experiment | Settles | Parameters | ADR |
|---|---|---|---|
| EXP-01 | sample rate | P-01, P-10 | 005 |
| EXP-02 | STFT resolution | P-02, P-03 | 005 |
| EXP-03 | peak picking | P-06…P-09, P-11 | 005 |
| EXP-04 | pairing | P-12…P-14 | 005 |
| EXP-05 | hash quantisation | P-15, P-16 (and P-17, P-18) | 005 |
| EXP-06 | offset tolerance | P-20 | 009 |
| EXP-07 | decision thresholds | P-21…P-23 | 011 |
| EXP-08 | pre-filtering | P-19 | 005 |
| EXP-09 | scaling / index benefit | — (benchmark) | 008 |

## 5. Change log

| Date | Change | Documents |
|---|---|---|
| 2026-12-23 | Initial specification pack drafted (v0.1.0-draft). Design-time checks run: SoundFile format support, loader error behaviour, throw-away algorithm prototype on synthetic audio (results in [05](05_FINGERPRINT_ALGORITHM.md) Appendix A). | all |
| 2026-12-23 | Candidate thresholds raised from `min_votes=15/strong_votes=40` to `20/50` after the prototype showed the chance-vote tail reaching 16 on a 100-song synthetic library. | 03, 05, 11 |
| 2026-12-23 | Environment hazards recorded (disk full; iCloud eviction of repository files). | 01, 03, 09, 11 |
| 2026-12-23 | Phase 01: the `pyproject.toml` skeleton in 03 §5 used `license = { file = "LICENSE" }`, which setuptools now reports as deprecated (removal deadline 2027-02-18). Changed to `license = "MIT"` + `license-files = ["LICENSE"]` and raised the build requirement to `setuptools>=77`. No runtime or contract impact. | 03 |
| 2026-12-23 | Phase 01 (OD-08, partial): `scipy` lower bound raised from `>=1.11` to `>=1.11.1` because 1.11.0 is a yanked PyPI release. Resolved and lowest-version results recorded in 03 §3.1–§3.2. Also recorded: `ruff >= 0.17` reformats Python code blocks inside Markdown, so `*.md` is excluded in `[tool.ruff]` to keep the specs byte-stable. | 03, 11 |
| 2026-12-23 | Process: owner asked for **five commits per phase**, each green on its own, with no `Co-Authored-By` trailer. Recorded in CLAUDE.md (Git), 09 §1.1 step 5, and 10 §11. | 09, 10 |
| 2026-12-23 | Phase 02 spec clarifications (owner-approved): WAV variants `WAVEX` and `RF64` are accepted and reported as `"WAV"` (`FORMAT_ALIASES`); a file that exists but cannot be opened raises `AudioFileNotFoundError` with the new template `Audio file cannot be read: {name}.`; the 04 §9 templates are the user-visible messages and pseudocode strings only fill `{reason}`; metadata counts come from the decoded array. MP3 test files are written by soundfile (no ffmpeg needed). Tooling: `experiments/**` may print; `soundfile` gets a mypy `ignore_missing_imports` override. | 03, 04, 09, 10 |
| 2026-12-23 | Phase 03 spec clarifications (owner-approved). **Contract (additive, 07 §12):** `peak_normalize` gains keyword-only `source_name: str = "<memory>"` so `SilentAudioError` can name the file; 07 §4.2 also records that `to_mono` returns a new array, that `resample` returns `x` itself for equal rates, and the high-pass short-input precondition (`ValueError` at 15 samples or fewer). **Message:** the `SilentAudioError` dBFS figure is derived from `min_peak_amplitude` (the default still reads −80 dBFS). **Measured filter limits (04 §6):** T-PRE-08 uses a faded tone and the 60 dB bound is no longer provisional (measured 63.9 dB on scipy 1.18.1 and 1.11.1); the default filter's transition band folds 6.0–6.5 kHz into 4.5–5.0 kHz at 20–55 dB, and upsampling leaks images of content near the source Nyquist, which corrects the earlier statement that upsampling creates no content above the source Nyquist. High-pass output is cast back to `float32` (04 §8). `preprocess_audio` is not added to the package root because 07 §9.1 does not list it. Tooling: `py.typed` ships as package data (PEP 561); `scipy` joins the mypy `ignore_missing_imports` override. | 03, 04, 07, 08, 10 |
| 2026-12-23 | Phase 04 spec clarifications (owner-approved). **Precision (05 §3.4–§3.5):** the STFT and dB conversion are computed in `float64` and stored as `float32`, which makes spectrograms bit-identical across NumPy 1.26 and 2.5 (a `float32` FFT differs in 39 % of cells). **Oracle (05 §3.3, 08 T-STFT-05):** the `Σw` constant is confirmed; the comparison adds `atol = 1e-6·max` because SciPy's `complex64` rounding dominates near-zero cells. **Gain invariance (05 §3.5, 08 T-STFT-10):** checked on every cell for power-of-two gains and within 60 dB of the maximum for other gains, because re-rounding `float32` input moves only cells below −71.9 dB. `SignalTooShortError` gets a message (05 §3.2). **Plots (07 §11):** new figures are created without `pyplot`. Block-size independence is tested by varying the module constant `FRAMES_PER_BLOCK`, not through a new argument. The example figure is generated by `experiments/plot_spectrogram_example.py` and not committed. | 03, 05, 07, 08 |
| 2026-12-24 | Phase 05 spec clarifications (owner-approved plan). **Synthetic corpus (07 §4.6, 08 §6.6, 09):** `make_song` moves forward from Phase 06 to Phase 05; its contract and design are recorded, with test IDs T-EV-14…18; its parameters shape test signals only and have no register entry. **Contract (additive, 07 §12):** 07 §4.4 states that `detect_peaks` returns an empty `PeakSet` when nothing in the band exceeds the floor, and that its arrays are read-only; 07 §3 defines `to_records` exactly (frame-centre time, bin frequency, `10 ** (dB / 20)`); 07 §11 states that `plot_peaks` draws markers only and sets the spectrogram's limits. **Tests (08 §9.5):** T-PK-10 compares `frames` and `bins` exactly and magnitudes within 10⁻⁴ dB; T-PK-09 also requires at least 0.7 × the bound. **Measured (05 §5.2, §5.3, §5.5; synthetic only):** steady tones produce exact ties (all 41 peaks of a 3 s tone); `make_song` gives 8.7 peaks/s against 17.0 for the Appendix A prototype's discarded generator, so the figures that rest on Appendix A (landmarks/s, storage estimate, chance-vote tail) are to be re-measured in Phases 06 and 08. | 03, 05, 07, 08, 09 |
| 2026-12-24 | Phase 06 spec clarifications (owner-approved plan). **Contract (additive, 07 §12):** `evaluation.metrics.posting_stats(hashes, song_ids) -> PostingStats`, a pure function on arrays (07 §4.7), replaces the `FingerprintRepository.posting_stats()` wording of 08 §4.3 (06 §7 keeps an optional SQL form); `FingerprintGenerator` is exported from the package root **lazily** (PEP 562), so `import sonic_fingerprint` still does not import SciPy (07 §9.1); 07 §4.5 records the exceptions of `pack_hash`/`unpack_hash`/`pack_hashes` and that `generate_landmarks` returns read-only arrays and empty arrays for fewer than two peaks; 07 §11 records how `plot_landmarks` rebuilds segments, picks an evenly spaced subset, and when it raises. **Serialisation (05 §8, 03 §8):** entry dtypes fixed; `from_bytes` rejects extra entries, wrong dtypes or shapes, and broken invariants, not only a bad version or missing entry; `numpy.savez` gets no `allow_pickle` argument (numpy 1.26 would store it as an entry); bytes carry zip timestamps, so bit-exactness refers to the decoded fields. **Tests (08 §9.6):** T-FP-14's bound becomes mean < 2 % and every pair < 5 % (the < 1 % first proposed is below what `make_song` produces: measured mean 1.13 %, max 3.08 %, mostly from its semitone grid); T-FP-13's *interior* is defined (147-frame margin). **Measurements recorded (synthetic only):** 42.8 landmarks/s and posting-list statistics (05 §6.2 notes and 05 §7.4; 06 §9). No parameter changed. | 03, 05, 06, 07, 08 |
| 2026-12-24 | **OD-09 resolved:** the repository moved from iCloud-synced `~/Documents/GitHub/sonic-fingerprint` to `~/dev/sonic-fingerprint` after iCloud evicted the git object store and `git push` failed; verified with `git fsck --full` before pushing. | 01, 03, 09, 11, CLAUDE.md |
| 2026-12-25 | Phase 07 spec clarifications (owner-approved plan). **Migrations (06 §3, §8):** `001_initial.sql` no longer contains `PRAGMA user_version`; the runner sets it as the last statement of the script's transaction. A new library's scripts, `meta` rows, and version are written in **one** transaction. `database.schema.load_migrations` checks script names, numbering `1…SCHEMA_VERSION`, and complete statements. An existing `<name>.bak-v<old>` backup is never overwritten (`DatabaseError`). **Open rules (06 §5, §8; 07 §7):** the file is identified before anything is written, so a non-SQLite file, another application's SQLite file, or a newer library is never modified (WAL and `synchronous` are set only after identification); `create=False` on a missing file raises `DatabaseError`; `:memory:` ignores `create`. **Duplicates (06 §6.1, §7; 08 T-DB-05, T-E2E-05):** the repository always raises `DuplicateSongError`; the `skip` policy is `Recognizer`'s (Phase 08); the same-title warning is logged only after `COMMIT`. **Contract (additive, 07 §12; 07 §7):** the precondition `len(fingerprint) > 0` of `add_song` is enforced with `ValueError`; `lookup`/`lookup_linear` accept any integer dtype (`TypeError`/`ValueError` otherwise) and ignore values outside `[0, 2**31)`; `LinearScanIndex` lives in `database/repository.py`; named constants `LOOKUP_SQL`, `LOOKUP_LINEAR_SQL`, `BUSY_TIMEOUT_MS`. **Tests (08):** T-DB-19 runs in the fast suite with a shortened busy timeout. **Measured (06 §9, synthetic only):** 48 B per row; indexed lookup 0.36 ms vs 15.7 ms for the `NOT INDEXED` scan, identical rows. | 06, 07, 08, 11 |
| 2026-12-31 | Phase 08 spec clarifications (owner-approved plan). **Contract (additive, 07 §12):** `AnalysisArtifacts.timings_ms` (per-stage ms from the generator); `Recognizer.config` property; `InMemoryIndex` lives in `matching/matcher.py` with the matcher's pure steps. **Deferred:** `identify(..., log=True)` arrives with schema v2 in Phase 11 (additive), so Phase 08's signatures omit it. **Matcher (05 §10.3, 07 §8):** only `best` carries a non-zero confidence score; songs missing from the catalogue are dropped before the status rule. **CLI (07 §10):** human output formats for `identify`, `list`, `stats`, `verify` and the skip line defined; exit 1 for unexpected errors; exit 3 also covers `ProcessingError` and `FingerprintError`; blank `--title` and `--top < 1` are usage errors; `--top` sets `matching.top_k`. **Tests (08 §10):** T-E2E-04 is also `slow`. The status rule is implemented now; its boundary tests (T-MT-10, T-MT-11) stay in Phase 09. | 05, 07, 08 |
| 2026-12-31 | Phase 09 spec clarifications (owner-approved plan). **Contract (additive, 07 §12):** `evaluation/augment.py` recorded as 07 §4.8 with `add_noise`, `apply_gain`, `crop`, `bandpass`, `reencode_mp3`. **Changed from 08 §7:** `reencode_mp3` takes and returns an array (`x, sr, bitrate_kbps`) instead of a path, and decodes with ffmpeg rather than soundfile. **Defined (08 §7):** pink noise as `1/√f`-shaped white noise without DC; "4th-order" band-pass as SciPy `butter(4)` applied with `sosfiltfilt`, tested one octave outside each edge below Nyquist; codec conditions run at 44.1 kHz because MPEG caps the bitrate below 32 kHz. **Deferred:** `reverb` and `speed_change` to Phase 10 with EV-05/EV-07. **New synthetic scenario `SYN-ROBUST` (08 §8):** a result file marked synthetic, never reported as accuracy. | 07, 08 |
| 2027-01-01 | Phase 10 split and Phase 10a spec additions (owner-approved plan). **Roadmap (09):** Phase 10 split into 10a (evaluation tooling, tested on generated audio) and 10b (real-music dataset, experiments, freeze, one test-split run, benchmark, results docs). **Contract (additive, 07 §12):** 07 §4.8 gains `reverb_impulse_response`, `reverb`, `speed_change`; new 07 §4.9 `evaluation/dataset.py`, 07 §4.10 accuracy/latency/hit metrics, 07 §4.11 `evaluation/benchmark.py`, 07 §4.12 `evaluation/scenarios.py` and the `python -m sonic_fingerprint.evaluation` command line (new modules `scenarios.py`, `__main__.py`, approved with the plan). **Dataset (08 §6):** manifest gains `file` and `genre`; split and per-track query seeding defined; unknown queries drawn at every length, false-accept rate reported per length and overall (owner decision). **Tests (08 §9.9):** T-EV-19 for `reverb`. **Rules amended:** 03 §11 permits `git rev-parse` / `git status` in the evaluation command line (needed for 08 §8's `git_sha` and `dirty`); 10 §3 and 10 §7 let `evaluation/__main__.py` print its results (T-ARCH-04 updated). **OD-07 resolved:** Jamendo. **Disk estimate (03 §6.4):** 3–4 GB for 400 full-length tracks. | 03, 07, 08, 09, 10, 11 |
| 2027-01-02 | **Phase 10b parameter freeze** (owner-approved: joint set A). ADR-005 Accepted; ADR-009 records `w = 2`; OD-02 partly resolved. **Defaults (03 §7.2, 05 §12):** `sample_rate` 8 000, `peak_max_hz` 3 600, `hop_length` 128, neighbourhood 11 × 21, `peak_floor_db` −60, `max_peaks_per_second` 15, `dt_quant_frames` 2, `highpass_hz` 100, `offset_tolerance_frames` 2; `config_id` `7d743e440aca77dc`. **05:** register gains a Status column and keeps each candidate value in brackets; new 05 §12.1 with the measurements and result files; notation table and derived numbers give frozen and candidate values; 05 §13 records that a *tie* is undefined and how the rule was applied, that EXP-07 sweeps `min_votes` × `min_ratio` only, and that the joint step compared three sets. **04 §6:** resampling table gains the 8 000 Hz column; the transition band at 8 kHz is measured (4.4–4.6 kHz folds into 3.4–3.6 kHz at 23–43 dB); memory figures for the frozen rate. 02 and README diagrams show 8 000 Hz. **Tests:** the stage tests keep the candidate values through `tests/candidate_config.py` (pytest `pythonpath = ["tests"]`) so the worked examples are still checked exactly; `test_config` pins the frozen register and its `config_id`; frozen-rate resampling tests added. **Thresholds (ADR-011 Accepted):** EXP-07 at 100 / 250 / 500 songs keeps `min_votes` 20, `strong_votes` 50, `min_ratio` 2.0. **Contract (additive, 03 §7.3):** TOML has no null, so `highpass_hz = 0` in a configuration file means `None` (`TOML_HIGHPASS_OFF`); needed once the default became 100 Hz. **Reproducibility:** the candidate baseline and the three joint sets are kept in `experiments/configs/`, each complete relative to the frozen defaults and checked to load to the configuration recorded in its result file. | 02, 03, 04, 05, 11 |
| 2026-12-23 | **Cross-document review** (scripted + manual). Checked: all links; every `§` reference resolves to a real heading; every FR/NFR/AC/US/ADR/EXP/OD/P/EV/test ID referenced is defined; each FR/NFR is traced to a phase; every catalogued test is required by exactly the phase doc 08 assigns it to; every `FingerprintConfig` default in 03 equals its row in 05 §12; no placeholders; every document has the header fields. **Fixed:** a leftover ellipsis placeholder inside a section reference in 07; an ambiguous bare section reference in 09 (it meant a section of 05); `backup_before_migrate` used in 06 but missing from `LibraryConfig` in 03; a Unicode-minus/ASCII mismatch in the parameter register; an incorrect statement about SQLite id reuse in 06. **SQL verified by execution:** the schema DDL in 06 was run against SQLite 3.55.0. **Not checked mechanically:** prose correctness of the mathematics, which was reviewed by reading. | 03, 05, 06, 07, 09 |
