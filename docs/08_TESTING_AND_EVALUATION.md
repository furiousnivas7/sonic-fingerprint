# 08 — Testing and Evaluation

| | |
|---|---|
| **Document ID** | SF-08 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | [01](01_PROJECT_REQUIREMENTS.md), [05](05_FINGERPRINT_ALGORITHM.md), [07](07_API_AND_MODULE_CONTRACTS.md) |
| **Defines** | How we prove Sonic Fingerprint is correct (tests) and how well it works (evaluation) |

---

## 1. Principles

1. **Correctness ≠ accuracy.** Unit/integration tests prove the code does what the spec says, using *synthetic* audio and run on every change. Evaluation measures how well recognition works on *real* music and is run on demand. A passing test suite says nothing about recognition accuracy on real recordings, and the documentation never implies otherwise.
2. **A phase is not done because the agent says so.** It is done when the listed tests pass, acceptance criteria are demonstrated, and the owner reviews ([09](09_DEVELOPMENT_ROADMAP.md) §1).
3. **Tests are specifications.** Each test ID below traces to a requirement or spec section; a failing test means the code or the spec is wrong and must be resolved, never deleted or loosened to pass.
4. **Determinism.** No test depends on wall-clock time, network, global random state, or the working directory. Randomness uses `numpy.random.default_rng(<fixed seed>)`.
5. **No test audio in git.** Unit-test audio is generated in code. Only small text manifests are committed.
6. **Measure, don't assume.** Performance and accuracy numbers in docs cite a result file.

## 2. Test types

| Type | Scope | Audio | Runs | Marker |
|---|---|---|---|---|
| **Unit** | One function/class | Synthetic, tiny (≤ ~3 s) | every change (seconds) | — |
| **Property / invariant** | Algorithmic properties (gain invariance, determinism, shift equivariance) | Synthetic | every change | — |
| **Integration** | Several modules together (generator → repository → matcher) | Synthetic corpus (≤ 10 songs) | every change | `integration` |
| **End-to-end** | CLI via subprocess; Streamlit via `streamlit.testing.v1.AppTest` | Synthetic | every change | `integration` |
| **Characterisation** | Documents observed third-party behaviour (e.g. truncated WAV) | Synthetic | every change | — |
| **Slow** | > ~5 s (larger corpora, memory profile) | Synthetic | before merge | `slow` |
| **Real-audio evaluation** | Accuracy, robustness, scaling | Licensed real tracks ([§6](#6-dataset-construction)) | on demand | `realdata` |
| **Codec** | Needs `ffmpeg` binary | Synthetic | when available | `ffmpeg` |

## 3. Test infrastructure

- `pytest`, markers as in [03](03_TECHNICAL_SPECIFICATION.md) §5; `--strict-markers`.
- Shared fixtures in `tests/conftest.py`: `tone(freq, dur, sr, amp)`, `write_wav(tmp_path, …)`, `synthetic_song(seed, dur)`, `tiny_library(tmp_path)` (10 songs, in-memory repository), `engine_config` (defaults).
- `tests/` mirrors `src/` (`tests/audio/test_loader.py`, …).
- Default fast command: `pytest -m "not slow and not realdata and not ffmpeg"` must finish in **< 60 s** on the reference MacBook (provisional).
- `realdata` tests (`tests/evaluation/test_realdata.py`, Phase 10b) check the committed manifest: licences, the recorded split, one track per artist, and every file's SHA-256. The audio checks need `SONIC_FP_DATA_DIR` set to the dataset folder; without it, or without the manifest, they skip with a reason.
- Coverage: `pytest --cov=sonic_fingerprint`; thresholds in NFR-07 (≥ 90 % on `signal_processing`, `fingerprint`, `matching`, `database`; ≥ 80 % overall). Coverage is a floor, not a goal; untested branches in error handling are the first to look at.
- Tests that need unavailable optional capabilities **skip with a reason** (`pytest.skip`/`skipif`); they never silently pass.

## 4. Metrics

### 4.1 Per-query outcomes

A query is **known** if its true song is registered in the library, **unknown** otherwise. A result is **accepted** iff `status ∈ {STRONG_MATCH, WEAK_MATCH}` (i.e. `best is not None`).

| Query | Result | Outcome |
|---|---|---|
| known | accepted, `best.song_id == truth` | **correct accept (CA)** |
| known | accepted, `best.song_id ≠ truth` | **wrong accept (WA)** |
| known | rejected | **miss (M)** |
| unknown | accepted | **false accept (FA)** |
| unknown | rejected | **correct reject (CR)** |

Inputs rejected *before* matching (e.g. `SilentAudioError`) are counted separately as `input_rejected` and excluded from the above; their number is reported.

### 4.2 Metrics

| Metric | Definition | Notes |
|---|---|---|
| **Top-1 accuracy** | known queries whose *rank-1 candidate* (`candidates[0]`, regardless of status) is the truth ÷ known queries | Ranking quality, independent of thresholds |
| **Top-5 accuracy** | truth ∈ `candidates[:5]` ÷ known queries | |
| **Recall** (identification rate) | CA ÷ known | Threshold-dependent |
| **Precision** | CA ÷ (CA + WA + FA) | Of all accepted answers, the share that is right |
| **False-accept rate (FAR)** | FA ÷ unknown | "False-positive rate" of the project blueprint |
| **Misidentification rate** | WA ÷ known | |
| **Miss rate** | M ÷ known | |
| **Offset error** | `|offset_frames − true_start_frames|` for CA | Median, p95 |
| **Latency** | per-stage `timings_ms` | median, p95, max over ≥ 30 timed runs after 3 warm-ups |
| **Throughput** | rows inserted/s at registration; hashes looked up/s | |

All proportions are reported with the count `n` and a **95 % Wilson score interval**. Differences smaller than the interval are not called improvements.

An **ROC-style curve** (recall vs FAR) is produced by sweeping `min_votes` (and `min_ratio`) over the dev split (EXP-07).

### 4.3 Index statistics (hash "collision" measurements, Phase 06/10)

Computed by `evaluation.metrics.posting_stats(hashes, song_ids)` ([07](07_API_AND_MODULE_CONTRACTS.md) §4.7; Phase 06) over a library's rows: fingerprints built in memory in Phase 06, the repository's rows from Phase 07 on. The last two rows need queries and matching and come in Phase 10.

| Statistic | Meaning |
|---|---|
| `n_rows`, `n_distinct_hashes` | size and spread |
| `mean_postings`, `p50`, `p99`, `max_postings` | posting-list length distribution |
| `share_hashes_multi_song` | fraction of distinct hashes appearing in ≥ 2 different songs |
| `false_hits_per_query_hash` | for known queries: hits belonging to songs *other than* the truth ÷ number of distinct query hashes |
| `hit_precision` | hits on the truth song ÷ all hits (known queries) |

## 5. Evaluation scenarios

| ID | Scenario | Purpose | Conditions | Primary metrics |
|---|---|---|---|---|
| **EV-01** | Exact excerpts | Baseline accuracy | clean; lengths 10 / 5 / 3 / 2 s | top-1, top-5, recall, offset error |
| **EV-02** | Additive noise | Noise robustness | white and pink; SNR ∞, 20, 10, 5, 0 dB; 5 s | top-1, recall, FAR |
| **EV-03** | Volume variation | Amplitude robustness | gain −30, −20, −10, 0 dB; +6 dB with hard clipping | top-1 |
| **EV-04** | Codec | Encoding differences | MP3 re-encode 128 and 64 kbps via ffmpeg | top-1 |
| **EV-05** | Playback conditions | Speaker/room robustness | phone band-pass 300–3 400 Hz; synthetic reverb RT60 0.3 s and 0.6 s | top-1 |
| **EV-06** | Unknown recordings | False-positive control | clips from tracks **not** in the library | FAR, ROC |
| **EV-07** | Speed change (limitation) | Characterise a known weakness | resample-based speed ±1 %, ±2 %, ±5 % | top-1 vs shift |
| **EV-08** | Scale and index | Search scalability; index vs linear scan | library 10 / 100 / 250 / 500 / 1 000 songs | latency, DB size, posting stats; identical results |

Each scenario runs on the **dev split** while tuning and on the **test split** once at the end ([05](05_FINGERPRINT_ALGORITHM.md) §13.2). EV-07 is expected to *fail* to recognise at larger shifts; its purpose is an honest limitation entry.

**EV-08 parity requirement.** For every query, indexed lookup and linear scan must return *identical* `HashHits`; any difference fails the benchmark.

## 6. Dataset construction

### 6.1 Principles

- Use only audio that is **owned**, **public domain**, or **licensed** for this use (NFR-09). Each track's licence is recorded.
- Audio itself is **not committed**. Only the manifest is.
- The choice of concrete sources is open decision **OD-07**, resolved at the start of Phase 10 by the owner. Candidate source types, *each requiring per-track licence verification*: Creative-Commons-licensed music collections (for example the Free Music Archive and Jamendo catalogues), public-domain recordings (for example classical recordings from archives that state their licence), and the owner's own recordings. For noise: synthetic white/pink noise (no licence issue) and the owner's own ambient recordings.

### 6.2 Manifest

`data/manifests/tracks.csv` (committed):

| Column | Meaning |
|---|---|
| `track_id` | stable id, e.g. `fma_000123` |
| `source`, `source_url` | where it came from |
| `title`, `artist` | metadata |
| `license`, `license_url` | recorded licence (required, non-empty) |
| `duration_s` | measured |
| `sha256` | of the file bytes (integrity and duplicate check) |
| `pool` | `dev` or `test` |
| `role` | `library` or `unknown` |
| `file` | path of the audio relative to `--data-dir`, `/`-separated; never absolute, never leaving the folder (Phase 10) |
| `genre` | genre used to stratify the split; may be empty, as may `artist` (Phase 10) |

A loader (`evaluation.dataset.load_manifest`) **rejects** rows with an empty licence (or any empty field except `artist` and `genre`), a duplicate `sha256`, `track_id` or `file`, or a pool or role outside the allowed values. A separate check verifies that on-disk files match their `sha256` before any run.

### 6.3 Size

Target pool **≥ 400 tracks** (Level 2), minimum viable **100**. If the source provides only 30-second clips, the "reference song" is a 30 s clip and excerpts are cut from it; this is documented as a limitation because real use involves full-length references. EV-08 additionally uses full-length tracks (or documented synthetic filler, clearly labelled) to reach large library sizes.

### 6.4 Splits

1. Seeded shuffle of all tracks (`SPLIT_SEED = 42`, a documented constant).
2. Assign by **track** to `dev` and `test` pools (50 / 50), stratified by genre if the source provides it. Pools are disjoint.
3. Within each pool: 80 % `library` (registered in that pool's database), 20 % `unknown` (never registered).

   Implementation (`evaluation.dataset.split_tracks`, Phase 10): genres in sorted order, each genre's sorted ids shuffled by one generator seeded with `SPLIT_SEED`; walking that order, tracks alternate `dev`, `test` (so pools differ by at most one track) and every fifth track of a pool is `unknown`. The result does not depend on input order. The split is computed once when the dataset is built and stored in the manifest's `pool` and `role` columns.
4. The dev and test libraries are **separate databases**. Parameters are tuned only against the dev library; the test library is first touched in the final run.

### 6.5 Query generation

Queries are specified in a seeded manifest, **generated on the fly, never stored as audio**:

- For each library track and each length ∈ {10, 5, 3, 2} s: 5 excerpts at start times drawn uniformly (in **samples**) from `[0, duration − length]`.
- An excerpt whose RMS is below −45 dBFS is re-drawn (≤ 10 tries, seeded); if still silent it is recorded as skipped.
- The same procedure on `unknown` tracks yields unknown queries.
- Each record: `track_id`, `start_sample`, `length_s`, `augmentation` (name + parameters), `seed`.
- Each track has its own generator, seeded by the query seed and the track id, so adding or removing a track never changes another track's excerpts. Excerpts are cut from the decoded track at its own sample rate, mixed to mono, so codec conditions see the original rate. The digest of every plan is recorded in the result file (`queries_sha256`).
- Unknown queries are drawn at **every** length the scenario uses, and the false-accept rate is reported per length and over all lengths (Phase 10 decision): with 5 s clips alone a pool has about 200 unknown queries, too few for a 95 % interval to show FAR ≤ 1 %.

### 6.6 Synthetic corpus (CI and unit tests)

`evaluation.synthetic.make_song(seed, duration_s, sample_rate)` produces deterministic music-like audio (random notes with harmonics, decays, light noise). It validates *correctness* and the pipeline plumbing. It is not used for any accuracy claim about real music. Contract: [07](07_API_AND_MODULE_CONTRACTS.md) §4.6. Delivered in Phase 05 (moved forward from Phase 06, where it was first planned), because peak-detection tests need music-like input.

Design (module constants in `synthetic.py`; they shape the test signal only and are not fingerprint parameters, so they have no entry in [05](05_FINGERPRINT_ALGORITHM.md) §12):

| Element | Choice |
|---|---|
| Notes | Onset gaps uniform 0.1–0.4 s; lengths uniform 0.15–0.6 s, so notes often overlap |
| Pitch | MIDI 45–84 uniform (A2 110 Hz to C6 1 047 Hz), equal temperament from A4 = 440 Hz |
| Partials | 4 harmonics; harmonic `h` has amplitude `uniform(0.3, 1) / h` and a random phase |
| Envelope | 5 ms linear attack, then exponential decay with time constant 0.4 × the note length |
| Noise | White, −40 dB relative to a unit-amplitude sine |
| Level | Peak-normalised to 0.9 |
| Sample rate | All random draws are made even for harmonics above the Nyquist frequency, so the same seed gives the same notes at every rate |

Measured with the candidate parameters: 8.7 peaks/s (five seeds × 30 s; [05](05_FINGERPRINT_ALGORITHM.md) §5.3). The Appendix A prototype used a different, discarded generator (17.0 peaks/s), so numbers from that appendix do not carry over.

### 6.7 Storage location

Dataset audio, built libraries, and result directories live **outside** iCloud-managed folders ([03](03_TECHNICAL_SPECIFICATION.md) §6.4) and are passed with `--data-dir`.

## 7. Augmentations (`evaluation/augment.py`)

All are pure functions of `(signal, parameters, rng)`, except `reencode_mp3`, which runs `ffmpeg`. Contracts: [07](07_API_AND_MODULE_CONTRACTS.md) §4.8. Phase 09 delivered `add_noise`, `apply_gain`, `crop`, `bandpass` and `reencode_mp3`; Phase 10 adds `reverb` (EV-05, test T-EV-19) and `speed_change` (EV-07, T-EV-13).

| Function | Specification | Test |
|---|---|---|
| `add_noise(x, snr_db, kind, rng)` | `kind ∈ {"white","pink"}`; noise power scaled so `10·log10(P_x / P_noise) = snr_db`, with `P` the mean square over the excerpt; `snr_db = ∞` returns `x`. Pink noise is white Gaussian noise multiplied by `1/√f` in the frequency domain, DC removed (power −3 dB per octave) | Measured SNR within **0.1 dB** |
| `apply_gain(x, gain_db, clip)` | multiply by `10^(gain_db/20)`; if `clip`, hard-clip to [−1, 1] | exact scaling; clipping respected |
| `crop(x, sr, start_sample, length_s)` | slice | length exact |
| `bandpass(x, sr, low_hz, high_hz)` | 4th-order Butterworth, zero-phase: SciPy `butter(4, …, "bandpass")` (an 8th-order filter) applied forwards and backwards | stop band ≥ 30 dB down one octave outside each edge that lies below the Nyquist frequency; pass band within 0.5 dB at the geometric centre |
| `reverb(x, sr, rt60_s, rng)` | convolve with an exponentially decaying white-noise impulse response (`reverb_impulse_response`: `round(rt60_s·sr)` samples, unit energy, no separate direct path), 60 dB decay in `rt60_s`; the output keeps the input's length | decay time of IR within 10 % (Schroeder backward integration, fitted from −5 to −25 dB; T-EV-19) |
| `speed_change(x, factor)` | resample by `factor` (nearest fraction with denominator ≤ 1 000) and reinterpret at the original rate (changes tempo **and** pitch) | length is `ceil(n/factor)`; a tone moves to `factor·f` (T-EV-13) |
| `reencode_mp3(x, sr, bitrate_kbps)` | `ffmpeg` (list args, no shell) encodes with LAME at a constant bitrate, then decodes with `ffmpeg` to mono `float32` at `sr`; the codec's delay and padding are kept. Below 32 kHz MPEG audio caps the bitrate (64 kbps at 11 025 Hz), so codec conditions run at 44.1 kHz | marker `ffmpeg`; skipped if absent |

## 8. Benchmark and reproducibility protocol

- **Machine state:** plugged in, no other heavy processes, library database on local non-iCloud storage; record CPU model, OS, RAM, Python / NumPy / SciPy / soundfile / SQLite versions, and git SHA with a `dirty` flag.
- **Timing:** `time.perf_counter()`; 3 warm-up runs discarded; ≥ 30 timed runs; report median, p95, min, max, and the per-stage breakdown.
- **Seeds:** every random draw from `default_rng(seed)`; seed recorded.
- **Command:** `python -m sonic_fingerprint.evaluation run --manifest data/manifests/tracks.csv --data-dir <dir> --scenario EV-01 --pool dev --out experiments/results/` (options and exit codes: [07](07_API_AND_MODULE_CONTRACTS.md) §4.12). It verifies the pool's files against the manifest first, and refuses `--pool test` when `--out` already holds a test result for the same scenario and configuration ([05](05_FINGERPRINT_ALGORITHM.md) §13.2). Libraries are built in `<data-dir>/work/` and deleted afterwards. The git SHA and `dirty` flag come from running `git` ([03](03_TECHNICAL_SPECIFICATION.md) §11).
- **Result layout (Phase 10):** the fields below, plus `title`, `note`, `per_length` and a `variants` list (one entry per configuration variant, or per library size for EV-08 / EXP-09) with each variant's configuration, library summary (songs, filler, rows, registration failures, posting statistics), per-condition results and `all`, `input_rejected`, `skipped_queries`, `queries_sha256`, `latency_ms`, and where asked `threshold_grid` (EXP-07, EV-06) and `lookup` (indexed vs linear). Top-level `results` are the first variant's.
- **Result file** (`experiments/results/<scenario>_<pool>_<UTC timestamp>_<gitsha>.json`):

```json
{
  "schema_version": 1, "scenario": "EV-01", "pool": "dev", "seed": 42,
  "git_sha": "…", "dirty": false, "created_at": "2026-…Z",
  "environment": {"python": "3.12.x", "numpy": "…", "scipy": "…", "soundfile": "…", "sqlite": "…",
                  "machine": "…", "os": "…"},
  "fingerprint_config": {…}, "fingerprint_config_id": "…", "matching_config": {…},
  "dataset": {"manifest_sha256": "…", "n_library": 0, "n_unknown": 0},
  "results": {"n": 0, "top1": {"value": 0.0, "ci95": [0.0, 0.0]}, "…": "…"},
  "input_rejected": 0
}
```

- **Synthetic scenario `SYN-ROBUST` (Phase 09):** `experiments/robustness_report.py` runs EV-01…06-style conditions on `make_song` audio and writes `experiments/results/SYN-ROBUST_synthetic_<UTC>_<gitsha>.json` in this layout, with `pool: "synthetic"` and a `note` field saying it is not evidence about real music. It checks plumbing and threshold behaviour only and calibrates nothing; it is not an EV scenario and its numbers must never be reported as accuracy.
- **Reproducibility check:** re-running a scenario with the same inputs and versions must reproduce the same accuracy numbers exactly (timings excluded). A mismatch is a defect. `scenarios.accuracy_view` drops the timing keys (`latency_ms`, `lookup`, `db_size_bytes`) and provenance for this comparison.
- **Report:** a generated Markdown table (`docs/evaluation-results.md`, Phase 13) built from result files only; no hand-typed numbers.

## 9. Unit-test catalogue

IDs are stable. "Phase" is the phase that must make the test pass. FR/NFR/section references show traceability.

### 9.1 Architecture and configuration (`tests/test_architecture.py`, `tests/test_config.py`)

| ID | Test | Verifies | Phase |
|---|---|---|---|
| T-ARCH-01 | Every package module imports with `streamlit` made unimportable | NFR-04, 02 §2.1 | 01 |
| T-ARCH-02 | `import sonic_fingerprint` does not import `matplotlib` | NFR-04 | 01 |
| T-ARCH-03 | AST scan: import direction obeys 02 §2.1 (e.g. `matching` ↛ `database`, `signal_processing` ↛ `audio`) | 02 §2.1 | 01 → ongoing |
| T-ARCH-04 | No `print(` in `src/` except `main.py` | NFR-11, 10 §7 | 01 → ongoing |
| T-CFG-01 | Default configs validate | 03 §7 | 01 |
| T-CFG-02 | Each invalid value (even neighbourhood, `2F+D>31`, negative rates, `min_votes>strong_votes`, …) raises `ConfigurationError` naming the field | 03 §7.1 | 01 |
| T-CFG-03 | TOML loads; unknown key rejected | 03 §7.3 | 01 |
| T-CFG-04 | Precedence args > env > TOML > defaults | 03 §7.3 | 01 |
| T-CFG-05 | `config_id` stable across runs; changes with any fingerprint-affecting field; unchanged by matching/library fields | 05 §12 | 01 |
| T-CFG-06 | Config dataclasses are immutable | 10 §2 | 01 |

### 9.2 Audio loading (`tests/audio/test_loader.py`) — FR-01…03

| ID | Test | Phase |
|---|---|---|
| T-AUD-01 | Mono WAV → shape `(n,1)`, float32, correct rate and duration | 02 |
| T-AUD-02 | Stereo WAV → shape `(n,2)` | 02 |
| T-AUD-03 | Sample rate and duration exact for 44 100 and 48 000 Hz | 02 |
| T-AUD-04 | FLAC decodes to the same samples as the source WAV (lossless) | 02 |
| T-AUD-05 | OGG loads (skip if unavailable) | 02 |
| T-AUD-06 | MP3 loads (skip if `MP3 ∉ available_formats()`) | 02 |
| T-AUD-07 | Missing path → `AudioFileNotFoundError` | 02 |
| T-AUD-08 | Directory path → `AudioFileNotFoundError` | 02 |
| T-AUD-09 | 0-byte file → `EmptyAudioError` | 02 |
| T-AUD-10 | Zero-frame WAV → `EmptyAudioError` | 02 |
| T-AUD-11 | Random bytes → `UnsupportedFormatError` | 02 |
| T-AUD-12 | Text file → `UnsupportedFormatError` | 02 |
| T-AUD-13 | Valid WAV named `.txt` loads (content sniffing) | 02 |
| T-AUD-14 | Decodable but unsupported format (AIFF) → `UnsupportedFormatError` | 02 |
| T-AUD-15 | 0.5 s audio → `AudioTooShortError` with `duration_s`, `minimum_s` | 02 |
| T-AUD-16 | Over-long header → `AudioTooLongError` raised **before** decoding (decode patched to fail) | 02 |
| T-AUD-17 | NaN in a float WAV → `CorruptAudioError` | 02 |
| T-AUD-18 | `BinaryIO` input works; `content_sha256` equals the file's | 02 |
| T-AUD-19 | Source file bytes unchanged after loading | 02 |
| T-AUD-20 | Returned array is float32, 2-D, read-only | 02 |
| T-AUD-21 | **Characterisation:** a truncated WAV loads as a shorter file (documents the limitation in 04 §3.3) | 02 |
| T-AUD-22 | Error messages contain the file name, not the directory path | 02 |

### 9.3 Preprocessing (`tests/audio/test_preprocessing.py`) — FR-04

| ID | Test | Phase |
|---|---|---|
| T-PRE-01 | Stereo → mono equals channel mean | 03 |
| T-PRE-02 | Mono input keeps length; output 1-D | 03 |
| T-PRE-03 | 44 100 → 11 025: length `ceil(n/4)` | 03 |
| T-PRE-04 | 48 000 → 11 025: length `ceil(n·147/640)` | 03 |
| T-PRE-05 | Equal rates: identity (no resampling) | 03 |
| T-PRE-06 | 1 kHz tone remains at 1 kHz ± 1 bin after resampling | 03 |
| T-PRE-07 | Upsampling 8 000 → 11 025: correct length | 03 |
| T-PRE-08 | 8 kHz tone at 44.1 kHz, faded in and out over 10 ms, attenuated ≥ 60 dB over the whole resampled output (measured 63.9 dB, [04](04_AUDIO_PROCESSING_SPEC.md) §6) | 03 |
| T-PRE-09 | Normalised peak is 1.0 ± 1e-6; `scale_factor` correct | 03 |
| T-PRE-10 | Gain-scaled inputs give identical `PreparedAudio` (1e-6) | 03 |
| T-PRE-11 | All-zero input → `SilentAudioError` | 03 |
| T-PRE-12 | Peak just below / above `min_peak_amplitude` → raises / passes | 03 |
| T-PRE-13 | No NaN/Inf for very quiet, clipped, and DC-offset inputs | 03 |
| T-PRE-14 | Input `AudioData` array is unchanged | 03 |
| T-PRE-15 | `source_sample_rate`, `source_n_channels`, `source_name` recorded | 03 |
| T-PRE-16 | `highpass_hz=None` leaves signal unchanged; with a cutoff, a 20 Hz tone is attenuated ≥ 20 dB | 03 |

### 9.4 STFT (`tests/signal_processing/test_stft.py`) — FR-05

| ID | Test | Phase |
|---|---|---|
| T-STFT-01 | Frame count equals `1 + (L−N)//H` | 04 |
| T-STFT-02 | Output shape `(N/2+1, K)`, dtype float32 | 04 |
| T-STFT-03 | Sine at `f` peaks at bin `round(f·N/fs)` (several `f`) | 04 |
| T-STFT-04 | Two tones → two maxima at the expected bins | 04 |
| T-STFT-05 | Matches `scipy.signal.stft` × `Σw` within rtol 1e-4 plus atol 1e-6·max (constant confirmed empirically; [05](05_FINGERPRINT_ALGORITHM.md) §3.3) | 04 |
| T-STFT-06 | One frame equals a naive `O(N²)` DFT | 04 |
| T-STFT-07 | Impulse → flat magnitude spectrum | 04 |
| T-STFT-08 | `L < N` → `SignalTooShortError` | 04 |
| T-STFT-09 | Result bit-identical for block sizes 1, 7, 2048 | 04 |
| T-STFT-10 | dB output: `max == 0`; gain-scaled input gives identical dB (tolerance 1e-4 dB): every cell for power-of-two gains, cells within 60 dB of the maximum for other gains ([05](05_FINGERPRINT_ALGORITHM.md) §3.5) | 04 |
| T-STFT-11 | `frequencies_hz` and `times_s` (centre times) correct | 04 |
| T-STFT-12 | Deterministic across repeated calls | 04 |
| T-STFT-13 | Near-silent input gives finite dB (no NaN/Inf) | 04 |

### 9.5 Peak detection (`tests/signal_processing/test_peaks.py`) — FR-06

| ID | Test | Phase |
|---|---|---|
| T-PK-01 | Single tone → peaks only within ±1 bin of the tone | 05 |
| T-PK-02 | Two well-separated tones → both detected | 05 |
| T-PK-03 | Two tones inside one neighbourhood → only the stronger | 05 |
| T-PK-04 | Component below `peak_floor_db` excluded; just above, included | 05 |
| T-PK-05 | Tones below `peak_min_hz` and above `peak_max_hz` excluded | 05 |
| T-PK-06 | `max_peaks_per_second` enforced per 1-s block; ties resolved by `(frame, bin)` | 05 |
| T-PK-07 | Flat spectrogram → at most the cap, deterministic | 05 |
| T-PK-08 | Sorted and unique by `(frame, bin)`; coordinates in range | 05 |
| T-PK-09 | Seeded white noise: peak density ≤ 1.3 × the `1/(p·q)` bound (statistical sanity); the test also requires ≥ 0.7 ×, which catches a neighbourhood larger than configured | 05 |
| T-PK-10 | Gain invariance: identical `frames` and `bins`; `magnitudes_db` within 10⁻⁴ dB ([05](05_FINGERPRINT_ALGORITHM.md) §5.5 notes) | 05 |
| T-PK-11 | Deterministic across calls | 05 |
| T-PK-12 | Peaks at the first/last frames and band edges are detected | 05 |
| T-PK-13 | Even neighbourhood size → `ConfigurationError` | 05 |

### 9.6 Fingerprint (`tests/fingerprint/`) — FR-07, FR-08

| ID | Test | Phase |
|---|---|---|
| T-FP-01 | `pack`/`unpack` round trip over random values and all boundary values | 06 |
| T-FP-02 | Vectorised `pack_hashes` equals scalar `pack_hash` element-wise | 06 |
| T-FP-03 | Out-of-range field → `FingerprintError` (never truncates) | 06 |
| T-FP-04 | Worked example `(93, 186, 17) → 6 118 673` | 06 |
| T-FP-05 | Config rejects `2F + D > 31` and bit widths too small for `max_bin`/`dt_max` | 06 |
| T-FP-06 | Quantisation floors `b // q` and `Δ // q` | 06 |
| T-FP-07 | Every landmark's `Δk ∈ [dt_min, dt_max]`; ≤ `fan_out` per anchor | 06 |
| T-FP-08 | `len ≤ fan_out · n_peaks`; last anchors have fewer targets | 06 |
| T-FP-09 | Sorted and unique by `(anchor_frame, hash)` | 06 |
| T-FP-10 | Same audio, repeated runs → identical arrays | 06 |
| T-FP-11 | Serialisation round trip bit-exact; bad version/missing entry → `SerializationError` (and every other malformed archive of [05](05_FINGERPRINT_ALGORITHM.md) §8 notes) | 06 |
| T-FP-12 | Gain invariance: `x` and `0.37·x` give identical fingerprints | 06 |
| T-FP-13 | Shift by `m·H` samples (zeros prepended, or samples cropped from the start): ≥ 95 % interior landmarks reappear at frame `±m` (provisional). *Interior:* anchor frame at least `peak_neighborhood_frames // 2 + target_dt_max_frames` (147) frames inside both the original and the shifted audio | 06 |
| T-FP-14 | Different synthetic songs (20 × 30 s): mean shared-hash fraction < 2 %, every pair < 5 % (provisional; bound from the measurement in [05](05_FINGERPRINT_ALGORITHM.md) §7.4) | 06 |
| T-FP-15 | Too few peaks → empty `Fingerprint`, no crash | 06 |
| T-FP-16 | `Fingerprint.config_id` equals the generator's | 06 |
| T-FP-17 | All hashes `< 2^31` and fit `uint32` | 06 |

### 9.7 Database (`tests/database/test_repository.py`) — FR-09…11, FR-22

| ID | Test | Phase |
|---|---|---|
| T-DB-01 | New DB: schema v1, `user_version = 1`, pragmas set (`foreign_keys` on) | 07 |
| T-DB-02 | `add_song`, `get_song`, `list_songs`, `get_songs` round trip | 07 |
| T-DB-03 | `songs.n_fingerprints` equals the row count | 07 |
| T-DB-04 | Data persists after closing and reopening the file | 07 |
| T-DB-05 | Duplicate `sha256` → `DuplicateSongError` (with `existing_song_id`), nothing written; `find_by_sha256` returns the stored song (the `skip` policy is `Recognizer`'s: T-E2E-05) | 07 |
| T-DB-06 | Same title+artist, different audio → allowed, `WARNING` logged | 07 |
| T-DB-07 | `remove_song` cascades; unknown id → `SongNotFoundError` | 07 |
| T-DB-08 | **Atomicity:** exception injected mid-insert leaves no song and no fingerprints | 07 |
| T-DB-09 | Foreign key enforced (insert with nonexistent `song_id` fails) | 07 |
| T-DB-10 | `lookup` equals brute-force filtering on random data | 07 |
| T-DB-11 | `lookup` with > 900 hashes (chunking) is correct and sorted | 07 |
| T-DB-12 | `EXPLAIN QUERY PLAN` of the lookup reports `USING COVERING INDEX idx_fingerprints_hash_cover` | 07 |
| T-DB-13 | Indexed `lookup` and `lookup_linear` return identical arrays | 07 |
| T-DB-14 | Different config → `ConfigMismatchError`; newer `user_version` → `SchemaVersionError` | 07 |
| T-DB-15 | Migration v1 → v2 keeps data and adds `recognition_log` | 11 |
| T-DB-16 | `verify_integrity` passes; detects a tampered `n_fingerprints` | 07 |
| T-DB-17 | `:memory:` database works; lookups sorted | 07 |
| T-DB-18 | CHECK constraints reject out-of-range `hash`, blank title | 07 |
| T-DB-19 | Reader works while a writer holds a transaction (WAL); a second writer gets `DatabaseBusyError` (busy timeout shortened, so it runs in the fast suite) | 07 |
| T-DB-20 | Paths with spaces and Unicode | 07 |

### 9.8 Matching (`tests/matching/test_matcher.py`) — FR-12…14

| ID | Test | Phase |
|---|---|---|
| T-MT-01 | Hand-computed vote example on tiny arrays | 08 |
| T-MT-02 | Window semantics for `w = 0, 1, 2` (boundary offsets included/excluded as specified) | 08 |
| T-MT-03 | Exact excerpt → correct song, offset within ±1 frame | 08 |
| T-MT-04 | Excerpt starting at an arbitrary *sample* → correct song | 08 |
| T-MT-05 | Empty library → `NO_MATCH`, reason `no_hash_hits` | 08 |
| T-MT-06 | Empty fingerprint → `NO_MATCH`, reason `insufficient_landmarks` | 08 |
| T-MT-07 | Unknown synthetic song → `NO_MATCH` | 09 |
| T-MT-08 | Ranking deterministic; ties by `song_id` | 08 |
| T-MT-09 | Two near-identical songs → `ambiguous_candidates` | 09 |
| T-MT-10 | Status boundaries: `v1 = min_votes−1 / min_votes / strong_votes−1 / strong_votes` | 09 |
| T-MT-11 | `confidence_score` formula, range [0,1], 0 for `NO_MATCH` | 09 |
| T-MT-12 | `InMemoryIndex` and `FingerprintRepository` give identical results (parity) | 08 |
| T-MT-13 | Result independent of query-landmark order | 08 |
| T-MT-14 | Diagnostics populated; `timings_ms` has `lookup` and `voting` | 08 |
| T-MT-15 | Fingerprint with a different `config_id` → `ConfigMismatchError` | 08 |
| T-MT-16 | `top_k` respected; `best is None` iff `NO_MATCH` | 08 |

### 9.9 Evaluation tooling (`tests/evaluation/`) — FR-15…17

| ID | Test | Phase |
|---|---|---|
| T-EV-01 | Metrics on a hand-built outcome table (precision, recall, FAR, miss, misidentification) | 10 |
| T-EV-02 | Top-1 / top-5 on hand-built candidate lists; Wilson interval values | 10 |
| T-EV-03 | `add_noise` measured SNR within 0.1 dB (white, pink) | 09 |
| T-EV-04 | `apply_gain` exact; clipping respected | 09 |
| T-EV-05 | `crop` exact lengths; reproducible with a seed | 09 |
| T-EV-06 | `bandpass` stop-band attenuation ≥ 30 dB | 09 |
| T-EV-07 | Query manifest identical for the same seed | 10 |
| T-EV-08 | Split disjoint, reproducible, respects 50/50 and 80/20 | 10 |
| T-EV-09 | Manifest validation rejects missing licence / duplicate hash | 10 |
| T-EV-10 | `reencode_mp3` runs (`ffmpeg` marker) | 09 |
| T-EV-11 | Latency percentile helper | 10 |
| T-EV-12 | Linear-scan baseline equals indexed lookup on a built library | 10 |
| T-EV-13 | `speed_change` length scaling | 10 |
| T-EV-14 | `make_song`: equal arguments give bit-identical output; different seeds differ | 05 |
| T-EV-15 | `make_song`: shape `(round(duration_s·fs),)`, `float32`, finite, peak 0.9, a new array per call | 05 |
| T-EV-16 | `make_song`: same notes at every sample rate (4 410 Hz direct vs 22 050 Hz band-limited: median spectrogram difference < 1 dB) | 05 |
| T-EV-17 | `make_song`: invalid duration or sample rate → `ValueError` | 05 |
| T-EV-18 | `make_song`: music-like (energy in the note range; many distinct loudest bins over time) | 05 |
| T-EV-19 | `reverb`: impulse-response decay time within 10 % of `rt60_s`; output keeps the input length | 10 |

### 9.10 Visualisation (`tests/visualization/test_plots.py`) — FR-19

| ID | Test | Phase |
|---|---|---|
| T-VIS-01 | `plot_waveform` and `plot_spectrogram` return an `Axes` under the `Agg` backend; axis labels/units set | 04 |
| T-VIS-02 | Importing `visualization.plots` does not import `matplotlib` until a plot function is called | 04 |
| T-VIS-03 | `plot_peaks` draws exactly `len(peaks)` markers | 05 |
| T-VIS-04 | `plot_landmarks` draws at most `max_landmarks` segments, reconstructed via `unpack_hash` | 06 |

## 10. Integration and end-to-end tests

| ID | Test | Phase |
|---|---|---|
| T-E2E-01 | Synthetic corpus (10 songs): register all, identify clean 5 s excerpts at random sample offsets — **all** correct | 08 |
| T-E2E-02 | Restart persistence: build a library in one process, identify in a fresh process (subprocess) | 08 |
| T-E2E-03 | Unknown synthetic clips are rejected | 09 |
| T-E2E-04 | CLI via subprocess: `register`, `identify`, `list`, `remove`, `stats`, `verify` (exit codes, stdout) | 08 |
| T-E2E-05 | CLI error paths: bad file, duplicate, missing song → exit codes and one-line stderr; `--on-duplicate skip` returns the existing song and writes nothing | 08 |
| T-E2E-06 | Robustness smoke on synthetic data: 10 dB SNR white noise, 5 s excerpts, top-1 ≥ 80 % (provisional; synthetic) | 09 |
| T-UI-01 | `AppTest`: upload a clip → result displayed; `NO_MATCH` displayed as "not recognised" | 11 |
| T-UI-02 | `AppTest`: register a song → appears in library; remove → disappears | 11 |
| T-UI-03 | `AppTest`: explorer renders waveform/spectrogram/peaks/landmarks without exception | 11 |
| T-UI-04 | `AppTest`: invalid file → `st.error` message; app keeps running | 11 |
| T-UI-05 | `AppTest`: analytics shows counts consistent with `stats()` and the recognition log | 11 |
| T-PERF-01 | `slow`: 10-minute stereo 44.1 kHz file registers with peak RSS below 1 GiB (measured with `resource`/`tracemalloc` as appropriate) | 12 |

T-E2E-01, 02, 04 and 05 are marked `integration`; T-E2E-04 starts a fresh interpreter for each of its eight commands (about 5 s) and is also marked `slow`. T-E2E-01 uses 10 songs of 30 s and two excerpts per song. T-E2E-03 and 06 use the same ten songs: T-E2E-03 identifies 40 unknown 5 s clips; T-E2E-06 identifies four noisy excerpts per song (40 queries; measured 34/40 with the committed seed, 85 %).

## 11. Phase gates

A phase's tests must all pass before it can be marked *Tested and verified* ([09](09_DEVELOPMENT_ROADMAP.md) §1). In addition: `ruff check`, `ruff format --check`, `mypy src` clean, and no previously passing test regressed.
