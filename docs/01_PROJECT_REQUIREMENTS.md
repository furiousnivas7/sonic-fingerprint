# 01 — Project Requirements

| | |
|---|---|
| **Document ID** | SF-01 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze (see [09](09_DEVELOPMENT_ROADMAP.md) §2) |
| **Last updated** | 2026-12-24 |
| **Audience** | Implementing engineer (Claude Code / Opus), reviewer (project owner) |
| **Authority** | Highest-precedence document. If any other document contradicts this one, this one wins and the other is wrong. |

---

## 1. Vision and objectives

**Sonic Fingerprint** is an audio identification engine built from the ground up with traditional digital signal processing (DSP). Given a short, possibly noisy recording, it identifies which song in a reference library the recording came from, and says how sure it is.

It is a simplified, fully transparent re-implementation of the *landmark-based* approach described in Wang, *An Industrial-Strength Audio Search Algorithm* (ISMIR 2003). It is an independent educational and portfolio project and is not affiliated with Shazam, Apple, or any commercial service.

### 1.1 Objectives

| ID | Objective |
|---|---|
| OBJ-1 | Identify a registered song from a short excerpt, without the user supplying a title. |
| OBJ-2 | Implement the whole pipeline ourselves (decode → preprocess → STFT → peaks → landmark hashes → indexed storage → offset-voting match). No fingerprinting library. |
| OBJ-3 | Prove it works with a **reproducible evaluation** on audio we are licensed to use, and report limitations honestly. |
| OBJ-4 | Keep the recognition engine independent of any UI so it can be tested, scripted, and reused. |
| OBJ-5 | Ship a documented, tested, versioned open-source GitHub project. |

### 1.2 Achievement levels

| Level | Meaning | In scope for v0.1.0? |
|---|---|---|
| **1 — Core** | Load references, fingerprint, store, recognise a matching clip. | Yes |
| **2 — Robust** | Short excerpts, noise, volume change, unknown-audio rejection, indexed matching, measured results. | **Yes — this is the release target** |
| **3 — Scalable** | Large library, tuned landmark selection, search optimisation, deep diagnostics. | No — only after Level 2 is reliable. Items are tracked as open decisions in [11](11_ARCHITECTURE_DECISIONS.md) §4. |

## 2. Problem statement

Comparing a short recording against whole audio files is slow, and it breaks as soon as the recording differs from the reference in volume, noise, encoding, or start position. We need a representation that is (a) compact, (b) stable under those differences, and (c) searchable by lookup rather than by scanning every song.

**Approach in one paragraph.** Convert audio to a spectrogram, keep only the strongest local spectral peaks (a sparse "constellation"), pair nearby peaks into *landmarks*, encode each pair as a compact integer hash, and store `(hash, song, time)` in an indexed table. To identify a clip, fingerprint it the same way, look up its hashes, and for each candidate song count how many matches agree on one consistent time offset. A song with many offset-consistent matches is the answer.

## 3. Functional requirements

Priority: **M** = must (release-blocking), **S** = should (expected; may slip with documented reason). *Phase* = the roadmap phase in [09](09_DEVELOPMENT_ROADMAP.md) in which it is delivered.

| ID | Requirement | Pri | Phase |
|---|---|---|---|
| FR-01 | Load WAV, FLAC, and OGG/Vorbis files. Load MP3 when the installed decoder supports it; otherwise fail with a clear, actionable error. | M | 02 |
| FR-02 | Report sample rate, channel count, sample count, duration, and detected format for every loaded file. | M | 02 |
| FR-03 | Reject invalid input with a specific, human-readable error: missing file, empty file, unsupported/unrecognised format, corrupt data, silent audio, too short, too long. Never crash with a raw library traceback. | M | 02 |
| FR-04 | Preprocess audio to a canonical form: mono, fixed sample rate, peak-normalised, finite values only. The source file is never modified. | M | 03 |
| FR-05 | Compute a magnitude and log-magnitude (dB) spectrogram with correct time and frequency axes. | M | 04 |
| FR-06 | Detect sparse spectral peaks. Peak density must be controllable through documented parameters. | M | 05 |
| FR-07 | Generate a deterministic fingerprint (landmark hashes with anchor times) from audio. Identical input and configuration give identical output. | M | 06 |
| FR-08 | Serialise and deserialise a fingerprint losslessly. | M | 06 |
| FR-09 | Register a reference song (title, artist, file path, duration) with its fingerprints in a persistent SQLite database. Registering the same audio twice is detected and handled. | M | 07 |
| FR-10 | Database contents survive application restarts. Hash lookup uses an index. | M | 07 |
| FR-11 | List and remove registered songs. Removing a song removes all of its fingerprints. | M | 07 |
| FR-12 | Identify an unknown clip: fingerprint it, look up hashes, vote on time offsets, rank candidate songs, and return title, artist, and match diagnostics. | M | 08 |
| FR-13 | Identify a short excerpt (≥ 2 s; ≥ 5 s recommended) starting at an arbitrary sample position inside a full-length reference. | M | 08 |
| FR-14 | Return a match status (`STRONG_MATCH`, `WEAK_MATCH`, `NO_MATCH`) and an *uncalibrated* confidence score. Unknown audio must be rejected rather than assigned an arbitrary song. | M | 09 |
| FR-15 | Provide controlled signal degradations (additive noise at a target SNR, gain change, cropping, band-limiting, optional re-encoding) and measure recognition under each. | M | 09 |
| FR-16 | Provide a reproducible evaluation harness: dataset manifest, query generation, metrics (top-1, top-5, precision, recall, false-positive rate, latency), and result files. | M | 10 |
| FR-17 | Benchmark indexed hash lookup against a linear scan and report the difference. | M | 10 |
| FR-18 | Provide a command-line interface: `register`, `identify`, `list`, `remove`, `stats`. | M | 08 |
| FR-19 | Provide plotting helpers for waveform, spectrogram, detected peaks, and landmarks. (Spectrogram plot is delivered with FR-05.) | S | 04, 11 |
| FR-20 | Provide a Streamlit dashboard with four sections: Identify Song, Song Library, Fingerprint Explorer, System Analytics. | M | 11 |
| FR-21 | Persist recognition history (time, status, song, votes, latency) for the analytics view. | S | 11 |
| FR-22 | Provide a library integrity check (SQLite integrity, foreign keys, per-song fingerprint counts, configuration consistency). | M | 07 |

## 4. Non-functional requirements

Targets marked **(provisional)** are first estimates. They are measured in Phase 10 and Phase 12. A missed provisional target is reported as a finding with its measured value. It is **not** silently relaxed.

| ID | Requirement |
|---|---|
| NFR-01 | **Determinism.** Same audio + same configuration + same dependency versions on the same machine gives bit-identical fingerprints. Cross-platform agreement is measured and reported, not promised (OD-06 in [11](11_ARCHITECTURE_DECISIONS.md)). |
| NFR-02 | **Latency (provisional).** On the project's reference MacBook: fingerprint a 5 s clip in < 1 s; identify it against a 500-song library in < 2 s end to end; register a 4-minute song in < 15 s. |
| NFR-03 | **Memory.** Registering a file of the maximum allowed duration (default 600 s) must not need more than ~1 GiB of RAM. STFT is computed in blocks (see [04](04_AUDIO_PROCESSING_SPEC.md) §11, [05](05_FINGERPRINT_ALGORITHM.md) §3.4). |
| NFR-04 | **Separation.** The `sonic_fingerprint` package imports no UI framework. Streamlit lives outside the package and is an optional extra. Matplotlib is imported lazily and only by the visualisation module. |
| NFR-05 | **Local and private.** No network access at runtime, no telemetry. Audio and fingerprints never leave the machine. |
| NFR-06 | **Reproducible evaluation.** Fixed seeds, committed dataset manifests with checksums and licences, recorded software versions, and machine-readable result files. |
| NFR-07 | **Code quality.** Fully type-annotated source passing `mypy --strict`; `ruff` clean; tests as required in [08](08_TESTING_AND_EVALUATION.md); line coverage ≥ 90 % on `signal_processing`, `fingerprint`, `matching`, and `database`, ≥ 80 % overall (provisional). |
| NFR-08 | **Data integrity.** Registration is atomic (all-or-nothing). Foreign keys are enforced. A database fingerprinted under one configuration refuses queries made under another. |
| NFR-09 | **Legal.** Only audio we own or are licensed to use goes into any test or evaluation set. No copyrighted audio is committed to the repository. Every evaluation track has a recorded licence. |
| NFR-10 | **Portability.** Primary: macOS (Apple silicon). Also supported: Linux. Python 3.11, 3.12, 3.13. |
| NFR-11 | **Observability.** Library code logs via the standard `logging` module (never `print`). Identification results carry per-stage timings. |
| NFR-12 | **Honest reporting.** The documentation distinguishes *implemented*, *tested*, and *measured*. Robustness and accuracy claims cite a result file. |

## 5. Supported input and expected output

### 5.1 Input

| Item | Specification |
|---|---|
| Formats | WAV, FLAC, OGG/Vorbis, MP3 (detected by file *content*, not extension — see [04](04_AUDIO_PROCESSING_SPEC.md) §3) |
| Channels | 1 or more; downmixed to mono by averaging |
| Sample rate | Any positive rate; resampled to the canonical rate |
| Duration | 1.0 s ≤ duration ≤ 600 s (configurable). Recommended query length ≥ 5 s |
| Source | File path, or an in-memory binary file object (used by the dashboard for uploads) |

### 5.2 Output of `identify`

A `RecognitionResult` ([07](07_API_AND_MODULE_CONTRACTS.md) §3) containing:

- `status`: `STRONG_MATCH`, `WEAK_MATCH`, or `NO_MATCH`
- best candidate: song id, title, artist, vote count, estimated offset (frames and seconds), unique matching landmarks, uncalibrated `confidence_score` ∈ [0, 1]
- up to `top_k` ranked candidates
- diagnostics: query landmark count, hash hits, number of candidate songs, runner-up votes, vote ratio, per-stage timings (ms)

A `confidence_score` is **not** a probability. See [05](05_FINGERPRINT_ALGORITHM.md) §10.

## 6. User stories

| ID | As a… | I want to… | So that… | FR |
|---|---|---|---|---|
| US-01 | music-library owner | register my tracks once | I can identify clips against them later | FR-09, FR-10 |
| US-02 | user with an unlabeled clip | give a 5-second recording and get a title | I do not need to know the title | FR-12, FR-13 |
| US-03 | user | be told clearly when the clip is *not* in my library | I am not misled by a wrong answer | FR-14 |
| US-04 | user | get an understandable error for a bad file | I know what to fix | FR-03 |
| US-05 | learner | see the waveform, spectrogram, peaks, and landmarks | I can understand how the fingerprint is built | FR-19, FR-20 |
| US-06 | maintainer | remove or re-add a song and trust the database | the library stays consistent | FR-11, FR-22 |
| US-07 | developer | call the engine from Python or the CLI without any UI | I can script and test it | FR-18, NFR-04 |
| US-08 | reviewer | read measured accuracy, latency, and limitations | I can judge the project's real quality | FR-16, FR-17, NFR-12 |

## 7. Scope

### 7.1 In scope (v0.1.0)

- Python package `sonic_fingerprint` with the pipeline in §2.
- SQLite fingerprint database with schema versioning.
- CLI and Streamlit dashboard (upload-based).
- Synthetic-audio test suite and a real-audio evaluation using licensed material.
- Complete documentation and a tagged release.

### 7.2 Explicitly excluded from v0.1.0

| Excluded | Why |
|---|---|
| Deep-learning / embedding-based recognition | Different technique; deliberately deferred ([11](11_ARCHITECTURE_DECISIONS.md) ADR-002). |
| Tempo- or pitch-shift invariance | Landmark hashes are not invariant to either. Documented limitation. |
| Cover-song, humming, or speech recognition | Different problem class. |
| Separating or identifying multiple simultaneous songs | Out of scope. |
| Continuous live-stream identification | Needs sliding-window orchestration; Level 3. |
| Live microphone capture | Undecided optional stretch (OD-01). Upload only in v0.1.0 unless decided otherwise at Phase 11. |
| Network services: REST API, cloud deployment, multi-user server | Local single-user tool. |
| External metadata lookup (MusicBrainz, Spotify) | Titles and artists are user-supplied at registration. |
| Distributed or non-SQLite storage | SQLite is sufficient to the Level 2 scale (≤ ~1000 songs). |
| Re-fingerprinting an existing library after a configuration change | Level 3 (OD-05). v0.1.0 requires re-registering. |
| Authentication, user accounts, DRM | Not applicable to a local tool. |

## 8. Project-level acceptance criteria (Level 2 release)

The release is accepted only when **all** of the following hold. Numeric targets are **provisional**; they are revisited once, after the baseline measurement in Phase 10, through a documented decision — not adjusted after seeing the final test-split result.

| ID | Criterion | Evidence |
|---|---|---|
| AC-01 | All required automated tests pass (unit, integration, end-to-end) on Python 3.11, 3.12, 3.13. | CI log |
| AC-02 | Every FR marked **M** is implemented and traceable to a passing test. | Traceability table in [09](09_DEVELOPMENT_ROADMAP.md) §6 |
| AC-03 | Clean 5 s excerpts: top-1 accuracy ≥ **95 %** on the held-out real-audio test split. | Result file |
| AC-04 | 5 s excerpts at **10 dB SNR** (white noise): top-1 accuracy ≥ **80 %**. | Result file |
| AC-05 | Unknown clips (not in the library): false-accept rate ≤ **1 %** at the frozen decision thresholds, while recall on clean 5 s excerpts is ≥ **90 %**. | Result file |
| AC-06 | Indexed lookup is faster than the linear-scan baseline at ≥ 100 songs; speed-up at 500 songs is reported (target ≥ 10×). Both return identical matches. | Benchmark file |
| AC-07 | NFR-02 latency targets are met, or the measured values are documented with an explanation. | Benchmark file |
| AC-08 | `docs/limitations.md` lists measured failure modes (including tempo/pitch change, very short clips, heavy noise). | Document |
| AC-09 | The evaluation dataset is documented with sources and licences; results reproduce from a documented command. | Manifest + README |
| AC-10 | A tagged `v0.1.0` release exists on GitHub; the dashboard has been demonstrated end to end. | Release page |

## 9. Constraints and assumptions

- Single developer machine (MacBook, Apple silicon). The default `python3` on the machine is 3.10, so commands in these docs name `python3.12` explicitly ([03](03_TECHNICAL_SPECIFICATION.md) §6).
- **Disk and iCloud hazard (observed during specification).** The machine's disk was ~100 % full, and the repository lives in `~/Documents`, which is synchronised by iCloud Drive ("Desktop & Documents"). Under disk pressure macOS evicted files in the repo — including `LICENSE` and freshly written documents — into cloud-only placeholders that could not be read back. Consequently the virtual environment, the library database, and all datasets must live **outside** iCloud-managed folders, and ≥ 5 GB of free disk is required before Phase 01 ([03](03_TECHNICAL_SPECIFICATION.md) §6.4). *Update 2026-12-24:* the repository itself has moved to `~/dev/sonic-fingerprint`, outside iCloud (OD-09).
- Real evaluation audio must be obtained from licensed sources; choosing them is open decision OD-07, resolved at the start of Phase 10.
- The project is MIT-licensed (`LICENSE` already present).

## 10. Glossary

| Term | Meaning |
|---|---|
| **Sample rate** | Audio samples per second (Hz). |
| **STFT** | Short-Time Fourier Transform: FFT applied to overlapping windowed frames. |
| **Frame** | One windowed segment of audio; frame index `k` starts at sample `k·hop_length`. |
| **Bin** | One frequency slot of an FFT; bin `b` ≈ `b · sample_rate / n_fft` Hz. |
| **Hop length** | Samples between consecutive frame starts. |
| **Spectrogram** | Magnitude of the STFT as a (bins × frames) array. |
| **dB re max** | Decibels relative to the spectrogram's own maximum (0 dB = loudest cell). |
| **Peak** | A spectrogram cell that is the maximum of its time–frequency neighbourhood and above the floor. |
| **Anchor / target** | The first / second peak of a landmark pair. The target lies in the anchor's *target zone*. |
| **Landmark** | An (anchor, target) peak pair. |
| **Hash** | Integer packing of (anchor bin, target bin, frame difference). |
| **Fingerprint** | The array of `(hash, anchor_frame)` for a piece of audio. |
| **Offset** | `reference_frame − query_frame` for one matching hash; consistent for a true match. |
| **Votes / score** | Number of matches agreeing on one offset (within tolerance) for a song. |
| **Posting list** | All `(song, frame)` rows sharing one hash value. |
| **Open set** | Queries may come from songs *not* in the library; the system must reject them. |
| **SNR** | Signal-to-noise ratio in dB. |
