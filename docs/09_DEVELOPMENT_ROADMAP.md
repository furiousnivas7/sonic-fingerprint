# 09 — Development Roadmap

| | |
|---|---|
| **Document ID** | SF-09 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | all other documents |
| **Defines** | The 13 implementation phases, the Specification Freeze gate, status tracking, traceability |

---

## 1. How work proceeds

### 1.1 The five-step loop (every phase)

| Step | Who | What |
|---|---|---|
| 1. **Understand** | owner + implementer | Re-read the phase below and the specs it cites. Raise questions. |
| 2. **Plan** | implementer | Inspect the repo; post a short plan: files to create/change, tests to write, specs relied on, risks. **Wait for owner approval before coding.** |
| 3. **Implement** | implementer | Small, reviewable changes on a branch `phase-NN-<slug>`. Tests first or alongside. |
| 4. **Verify** | implementer, then owner | Run the required tests and the full local gate ([03](03_TECHNICAL_SPECIFICATION.md) §6.2). Show real output. Demonstrate each acceptance criterion. |
| 5. **Commit and push** | owner approves | Only verified changes; reviewed diff; meaningful messages. The implementer hands over **five commits per phase** ([10](10_CODING_STANDARDS.md) §11), each verified green on its own. Never commit or push without approval. |

### 1.2 The five statuses

Each phase carries a status that is only advanced by evidence:

| Status | Meaning | Evidence required |
|---|---|---|
| **Planned** | Specified, not started | — |
| **Implemented** | Code written | Diff exists |
| **Tested and verified** | Required tests pass; acceptance criteria demonstrated | Pasted test/CLI output; lint and mypy clean |
| **Committed and pushed** | In git history on GitHub | Commit hash |
| **Released/deployed** | Part of a tagged release | Tag / release link |

A phase is **not complete because the implementer says so**. "Done" means *Tested and verified* at least, and the owner has seen the evidence.

### 1.3 Global definition of done (applies to every phase, in addition to its own)

1. All tests required by the phase pass; no previously passing test regressed.
2. `ruff check .`, `ruff format --check .`, and `mypy src` are clean.
3. New code follows [10](10_CODING_STANDARDS.md); no unexplained constants; every parameter lives in config.
4. Any divergence from a specification is **documented**: the spec is updated, or an ADR/change-log entry is added to [11](11_ARCHITECTURE_DECISIONS.md), in the same change. Silent divergence is a defect.
5. The status board (§3) is updated with evidence.
6. Documentation touched by the phase (README usage, docstrings) is current.
7. The owner has reviewed the diff.

## 2. Phase 0 — Specification Freeze

The freeze is the gate between *specification* (this pack) and *implementation*.

### 2.1 Checklist

| # | Condition | Where it is satisfied | Status |
|---|---|---|---|
| F-1 | No unresolved contradictions in module interfaces | [07](07_API_AND_MODULE_CONTRACTS.md); cross-document review log (§2.2) | Reviewed; awaiting owner |
| F-2 | Algorithm sufficiently specified (parameters justified, pseudocode, formulas) | [05](05_FINGERPRINT_ALGORITHM.md) | Reviewed; awaiting owner |
| F-3 | Database schema agreed | [06](06_DATABASE_DESIGN.md) | Awaiting owner |
| F-4 | Testing strategy documented, IDs assigned | [08](08_TESTING_AND_EVALUATION.md) | Awaiting owner |
| F-5 | Every phase has measurable acceptance criteria | §5 | Awaiting owner |
| F-6 | Unresolved experiments and open decisions explicitly listed | [05](05_FINGERPRINT_ALGORITHM.md) §13; [11](11_ARCHITECTURE_DECISIONS.md) §4 | Done |
| F-7 | Environment hazards recorded | [03](03_TECHNICAL_SPECIFICATION.md) §6.4 | Done; **needs owner action** (§2.3 item 2) |
| F-8 | Owner approval recorded | — | **Pending** |

A freeze does **not** fix every parameter permanently. Parameters in [05](05_FINGERPRINT_ALGORITHM.md) §12 are *candidates* that experiments may change through documented decisions. What freezes is the **structure**: module boundaries, data types, algorithm shape, schema, and test strategy. After the freeze, changing those requires the contract-change process ([07](07_API_AND_MODULE_CONTRACTS.md) §12).

### 2.2 Cross-document review log

| Date | Reviewer | Scope | Result |
|---|---|---|---|
| 2026-12-23 | documentation author (Claude Sonnet) | Automated pass: parameter values identical across docs; every FR mapped to a phase and tests; every cited test ID, ADR, EXP, OD, section, and file link exists | See [11](11_ARCHITECTURE_DECISIONS.md) §5 for findings and fixes |
| *(pending)* | owner | Read-through of 01, 05, 06, 07, 09 | — |

### 2.3 Decisions requested from the owner before the freeze

1. **Deviations from the blueprint** (all explained in [11](11_ARCHITECTURE_DECISIONS.md)): schema column names and extra columns (ADR-008); functions for stateless stages with classes only where state exists (ADR-012); the numbered spec docs are the architecture/algorithm/database documentation instead of duplicate `docs/architecture.md` etc. (ADR-019); extra modules (`config`, `errors`, `models`, `engine`, `visualization`). *Approve or amend.*
2. **Environment (action required).** The disk was ~100 % full and the repo is in an iCloud-synced folder; files were evicted during this work ([03](03_TECHNICAL_SPECIFICATION.md) §6.4). Before Phase 01: free ≥ 5 GB, and either move the repo out of iCloud or accept that venv, data, and the database live outside it. *Resolved 2026-12-24: the repository moved to `~/dev/sonic-fingerprint` (OD-09).*
3. **MP3 policy:** decode with SoundFile/libsndfile only (verified: MP3 supported in the design-time environment); no FFmpeg dependency (ADR-016). *Confirm.*
4. **Candidate thresholds** (`min_votes = 20`, etc.) are derived from synthetic audio and will be recalibrated on real data in Phase 10. *Confirm that this is acceptable as a starting point.*
5. **Level 2 acceptance numbers** ([01](01_PROJECT_REQUIREMENTS.md) §8: 95 % / 80 % / FAR ≤ 1 % …). *Confirm or adjust once, now.*
6. **Evaluation data sources** (OD-07) may be decided later, but must be decided before Phase 10. *Decided 2027-01-01: Jamendo.*

## 3. Status board

Update with evidence (test output summary, commit hash, tag). Initial state:

| Phase | Title | Planned | Implemented | Tested & verified | Committed & pushed | Released |
|---|---|:-:|:-:|:-:|:-:|:-:|
| 00 | Specification & freeze | ✅ | ✅ (drafted) | ⬜ (owner review) | ⬜ | ⬜ |
| 01 | Project foundation & architecture | ✅ | ✅ | ✅ | ✅ (`dd1fabc`; merged to `main`, PR #2) | ⬜ |
| 02 | Audio ingestion & validation | ✅ | ✅ | ✅ (owner approved) | ✅ (`2f9ade2`…`14d0e88`; merged to `main`, PR #3) | ⬜ |
| 03 | Audio preprocessing | ✅ | ✅ | ✅ (owner approved) | ✅ (`698a259`…`b112fc6`; merged to `main`, PR #4) | ⬜ |
| 04 | FFT & spectrogram | ✅ | ✅ | ✅ (owner approved) | ✅ (`bbb9c02`…`72885eb`; merged to `main`, PR #5) | ⬜ |
| 05 | Frequency peak detection | ✅ | ✅ | ✅ (owner approved) | ✅ (`a3bb866`…`136d27d`; merged to `main`, PR #6) | ⬜ |
| 06 | Fingerprint generation & hashing | ✅ | ✅ | ✅ (owner approved) | ✅ (`ba3a0e3`…`31c9ca9`; merged to `main`, PR #7) | ⬜ |
| 07 | Fingerprint database & indexing | ✅ | ✅ | ✅ (owner approved) | ✅ (`3816342`…`06d01d7`; merged to `main`, PR #8) | ⬜ |
| 08 | Song matching engine (+ CLI) | ✅ | ✅ | ✅ (owner approved) | ✅ (`c94c82b`…`ebc4173`; merged to `main`, PR #9) | ⬜ |
| 09 | Confidence scoring & robustness | ✅ | ✅ | ✅ (owner approved) | ✅ (`c66c1c8`…`37431d1`; pushed, not merged to `main`) | ⬜ |
| 10a | Evaluation tooling | ✅ | ✅ | ✅ (awaiting owner review) | ⬜ | ⬜ |
| 10b | Real-music evaluation & benchmarking | ✅ | ⬜ | ⬜ | ⬜ | ⬜ |
| 11 | Application interface | ✅ | ⬜ | ⬜ | ⬜ | ⬜ |
| 12 | Testing, optimisation & reliability | ✅ | ⬜ | ⬜ | ⬜ | ⬜ |
| 13 | Documentation, release & publication | ✅ | ⬜ | ⬜ | ⬜ | ⬜ |

**Evidence.** *Phase 01:* 205 tests pass on Python 3.12.16 with the latest dependencies and on Python 3.11.13 with every dependency at its lowest allowed version; `ruff check`, `ruff format --check`, and `mypy --strict src` are clean; coverage 95 % (uncovered: the empty skeletons of later phases, the `__main__` guard, and the "package not installed" version fallback). Required tests T-ARCH-01…04 and T-CFG-01…06 pass, and mutation checks confirmed the architecture and parameter-pinning tests fail when the rules are broken. Committed locally as `dd1fabc` by the owner; not pushed ([03](03_TECHNICAL_SPECIFICATION.md) §3.1–§3.2 for versions).

*Phase 02:* 251 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1 (libsndfile 1.2.0), with no skips: MP3 and OGG were available in both. `ruff`, `ruff format --check`, `mypy --strict src` clean; `audio/loader.py` coverage 100 %. Required tests T-AUD-01…22 pass, plus tests for WAVEX/RF64, unreadable files, read errors, the MP3 upgrade hint, non-seekable streams, and the header/decoded mismatch warning. Six mutation checks (drop the existence pre-check, decode before the duration check, drop the WAV aliases, leave samples writeable, skip the finite check, leak the full path into messages) were each caught. `experiments/demo_loader_errors.py` prints every error message; its output matches the [04](04_AUDIO_PROCESSING_SPEC.md) §9 templates. One test-construction error was found and fixed during the phase: T-AUD-04 first wrote *float* data, and libsndfile's WAV and FLAC encoders quantise floats differently, so the test now writes integer PCM.

*Phase 03:* 311 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0 and scipy 1.11.1, with no skips. `ruff`, `ruff format --check`, `mypy --strict src` clean; `audio/preprocessing.py` coverage 100 %. Required tests T-PRE-01…16 pass, plus tests for the full [04](04_AUDIO_PROCESSING_SPEC.md) §6 rate table, in-band upsampling, the configurable silence message, high-pass order and dtype, the high-pass short-input precondition, read-only output, and determinism. Measured (04 §6): an 8 kHz tone at 44.1 kHz is attenuated 63.9 dB, identical on both SciPy versions; the filter's transition band is recorded there as a known limitation. Ten mutation checks: nine were caught (no float32 cast after the high-pass, `<=` in the silence check, a view from `to_mono`, writeable output, up/down swapped, no equal-rate shortcut, an ASCII minus in the message, the file name not passed on, the high-pass moved after normalisation). One survived as expected: removing the cast after `resample_poly` changes nothing, because both SciPy versions already return `float32`; the cast stays as the guard 04 §6 asks for. A wheel built from the tree contains `py.typed`.

*Phase 04:* 361 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, and matplotlib 3.8.0, with no skips (one third-party deprecation warning from matplotlib 3.8.0, [03](03_TECHNICAL_SPECIFICATION.md) §3.1). `ruff`, `ruff format --check`, `mypy --strict src` clean; `signal_processing/stft.py` and `visualization/plots.py` coverage 100 %. Required tests T-STFT-01…13 and T-VIS-01…02 pass, plus tests for dropped trailing samples, `float64` precision (bit for bit), unmodified inputs, read-only output, configuration changes, an end-to-end spectrogram from 44.1 kHz audio, centred image extents, `db_range`, drawing on a supplied `Axes`, per-channel waveforms, and pyplot-free figures. Measured ([05](05_FINGERPRINT_ALGORITHM.md) §3.3–§3.5): SciPy oracle constant `Σw = 512` confirmed; spectrograms bit-identical on NumPy 2.5.5 and 1.26.0; 600 s of audio in about 0.1 s. Twelve mutation checks were all caught. Two test-construction errors were found and fixed: the impulse test assumed the impulse sat at a frame centre, and the gain test compared cells whose values are set by `float32` re-rounding of the scaled input (05 §3.5). Example figure: `experiments/plot_spectrogram_example.py --out PATH` (two tones, chirp, clicks, noise, a −40 dB tone); rendered and checked, not committed; approved by the owner together with the narrower gain test.

*Phase 05:* 411 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning). `ruff`, `ruff format --check`, `mypy --strict src` clean; `signal_processing/peaks.py`, `evaluation/synthetic.py`, `models.py`, and `visualization/plots.py` coverage 100 %. Required tests T-PK-01…13 and T-VIS-03 pass, plus T-EV-14…18 for `make_song` (moved forward from Phase 06) and tests for neighbourhood orientation, exact band-crop cells, plateau ties, the empty result, end-to-end gain through preprocessing, the debug log line, and `to_records`. Seventeen mutation checks were all caught; two of the mutants first had to be corrected (they did not test what they claimed), and one gap was closed: T-VIS-03 did not check `plot_peaks`' axis limits until the mutant that drops them survived. One bug was found by the new tests before any commit: with no peaks the per-second cap raised `ValueError` instead of returning an empty `PeakSet`. Measured ([05](05_FINGERPRINT_ALGORITHM.md) §5.2–§5.5; **synthetic audio only**): 8.7 peaks/s with the candidates; neighbourhood, floor, and cap each move density in the expected direction (13.9 / 8.7 / 5.6, 8.5 / 8.7 / 18.3, 8.3 / 8.7 / 8.7 peaks/s); white noise at 1.02 × the `1/(p·q)` estimate; peak sets bit-identical on both NumPy/SciPy version pairs; steady tones produce exact ties; 220 ms for 600 s of audio. Report and figure: `experiments/peak_density_report.py --out PATH`; rendered and checked, not committed; **owner inspection pending**.

*Phase 06:* 511 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning). `ruff`, `ruff format --check`, `mypy --strict src` clean; `fingerprint/hashing.py`, `fingerprint/generator.py`, `evaluation/metrics.py`, `models.py`, and `visualization/plots.py` coverage 100 %. Required tests T-FP-01…17 and T-VIS-04 pass, plus a comparison of `generate_landmarks` with a plain-Python copy of the [05](05_FINGERPRINT_ALGORITHM.md) §6.2 loop (several songs, zones, fan-outs, quantisation steps), zone edges, earliest-target and duplicate rules, every malformed-archive case, a refused pickle, the lazy package export, and `posting_stats`. 26 of 26 mutations of the new code are caught (bit layout, range checks, quantisation, target choice, zone edges, sort, de-duplication, read-only outputs, pickle, extra entries, invariant checks, `config_id`, eager SciPy import, landmark subset, plot times, percentile method). Fingerprints of five fixed inputs are bit-identical across numpy 1.26.0 / scipy 1.11.1 and numpy 2.5.5 / scipy 1.18.1, and archives written by either decode exactly in the other. Hash statistics on synthetic songs (`experiments/hash_stats_report.py`; not evidence about real music): 42.8 landmarks/s; mean shared-hash fraction between different songs 1.13 % (max 3.08 %); 100 songs × 40 s: 169 826 rows, mean 1.68 rows per hash, p99 6, max 45, 37.6 % of hashes in ≥ 2 songs; largest hash < 2²⁵ ([05](05_FINGERPRINT_ALGORITHM.md) §7.4). Deviations from the plan text, approved with the plan: T-FP-14's bound is mean < 2 % and every pair < 5 % (not < 1 %); `posting_stats` is an array function in `evaluation/metrics.py`; `FingerprintGenerator` is exported lazily.

*Phase 07:* 614 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning); both interpreters link SQLite 3.55.0, so older SQLite libraries are untested. `ruff`, `ruff format --check`, `mypy --strict src` clean; `database/schema.py` coverage 100 %, `database/repository.py` 99 % (the one uncovered line logs a warning when a file system refuses WAL). Required tests T-DB-01…14 and 16…20 pass, plus the open rules (a missing file with `create=False`, an empty file, a folder, a non-SQLite file and another application's SQLite file, both left byte-identical and not switched to WAL, a missing config id, a lock held during identification), the migration runner on a pretend schema 2 (backup, no backup, refusing to overwrite an earlier backup, a failed script leaving version and data unchanged, a failed creation leaving an empty file), `KeyboardInterrupt` between insert chunks, query dtypes and impossible hash values, and a generated song whose lookup returns every one of its landmarks. 27 of 27 mutations of the new code are caught (foreign keys, both rollbacks, lookup chunking, `NOT INDEXED`, both configuration guards, the count check, the newer-schema and foreign-file guards, where `user_version` is set, sorting, read-only output, impossible hashes, duplicate detection, busy mapping, the timing and case folding of the same-title warning, backup creation and overwrite, re-run migrations, empty fingerprints, a dropped row, SQLite's integrity result, the creation transaction, migration numbering and completeness); one further candidate survived because the clause it removed (excluding the song's own SHA-256 from the same-title query) was redundant, and that clause was deleted. A wheel built from the tree contains `001_initial.sql`. Synthetic library (`experiments/db_lookup_report.py`; not evidence about real music): 100 songs × 40 s, 169 826 rows in 8.1 MB (48 B per row), 189 000 rows/s inserted; for twenty 5 s excerpts the indexed lookup took a median 0.36 ms and the `NOT INDEXED` scan 15.7 ms, with identical rows; the lookup plan is `SEARCH fingerprints USING COVERING INDEX idx_fingerprints_hash_cover`. Deviations, approved with the plan: the `skip` half of T-DB-05 is `Recognizer`'s (T-E2E-05, Phase 08); T-DB-19 runs in the fast suite with a shortened busy timeout.

*Phase 08:* 699 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning). `ruff`, `ruff format --check`, `mypy --strict src` clean; `matching/matcher.py`, `engine.py` and `main.py` coverage 100 %. Required tests T-MT-01…06, 08, 12…16 and T-E2E-01, 02, 04, 05 pass, plus the window and mode tie rules, pairing of repeated hashes, the decision rule's order, the score on `best` only, songs missing from the catalogue, `InMemoryIndex` validation, the duplicate policy from the argument and from the configuration, the landmark minimum, file and file-object sources, the `SONIC_FP_DB` and `db_path` overrides, a library from another configuration, persistence across recognizers, every CLI exit code (0–7) with one-line errors and a traceback only at `DEBUG`, and the lazy `Recognizer` export. 27 of 28 mutations of the new code are caught (window width, window and mode ties, offset sign, ranking ties, the ratio rule, `top_k`, unique landmarks, scores on non-best candidates, missing catalogue songs, the config check, read-only rows, offset seconds, both duplicate policies, the landmark minimum, the `load` timing, the `db_path` override, `file_path`, the duplicate and verify exit codes, the DEBUG-only traceback, `--top`, JSON enums, the skip line, a stage name, an eager `Recognizer` import); the survivor (`v1 < min_votes` changed to `<=`) is the boundary that T-MT-10 tests in Phase 09. Synthetic library (`experiments/match_report.py`; not evidence about real music): 100 songs × 30 s; 100 of 100 known 5 s excerpts at random sample offsets identified (96 `STRONG_MATCH`, 4 `WEAK_MATCH`), best votes 39–218 (median 109), runner-up at most 18, offset error at most 0.80 frames; 100 of 100 unknown 5 s clips `NO_MATCH`, chance votes at most 16 against `min_votes` 20; `identify_audio` median 4.5 ms per 5 s clip (lookup 0.37 ms, voting 1.15 ms). The chance-vote margin (16 vs 20) is small and synthetic; thresholds are calibrated on real music in Phase 10 (EXP-07), not here.

*Phase 09:* 811 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning; ffmpeg present, so the `ffmpeg` tests ran). `ruff`, `ruff format --check`, `mypy --strict src` clean; `evaluation/augment.py` coverage 100 %. Required tests T-MT-07, 09, 10, 11, T-EV-03…06, 10 and T-E2E-03, 06 pass: every status boundary (19/20/49/50 votes, a ratio of exactly 2.0 accepted and 40/21 rejected, rule order) with hand-built fingerprints so each vote count is exact; the score formula, its range, monotonicity and 0 for every `NO_MATCH`; 20 unknown songs rejected; a same-song duplicate (gain −0.1 dB, and 40 dB noise) gives `ambiguous_candidates`; SNR within 0.1 dB (white and pink, +20 to −5 dB), pink falling 3 dB per octave; exact gain and clipping; exact crop lengths and seeded reproducibility; band-pass ≥ 30 dB down one octave out; MP3 round trips at 128 and 64 kbps with the bitrate honoured at 44.1 kHz. T-E2E-06 measured 34/40 (85 %) against the 80 % bar; T-E2E-03 rejected 40 of 40 unknown clips. 21 of 21 mutations caught (SNR and gain dB factors, pink shaping and DC, silent and unknown-kind checks, clipping, crop length and bound, filter order and direction, band check, bitrate, decode rate, all three status boundaries, rule order, both score terms), including the Phase 08 survivor. Synthetic robustness (`experiments/results/SYN-ROBUST_synthetic_20261231T171843Z_ebc4173.json`; not evidence about real music; calibrates nothing): 100 songs × 30 s, 100 queries per condition, no misidentification and no false accept in any condition (unknown clips: best votes at most 16, clean or with 10 dB noise); identical results on numpy 1.26/scipy 1.11.1 and numpy 2.5/scipy 1.18.1, and on a re-run. Deviations, approved with the plan: `reencode_mp3` takes an array; `reverb` and `speed_change` moved to Phase 10.

*Phase 10a:* 1036 tests pass on Python 3.12.16 (latest dependencies) and on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, with no skips (the same matplotlib 3.8.0 warning). `ruff`, `ruff format --check`, `mypy --strict src` clean; every module in `evaluation/` has 100 % coverage (total 99 %). Required tests T-EV-01, 02, 07, 08, 09, 11, 12, 13 and 19 pass: outcome classification and accuracy summaries; Wilson intervals equal to SciPy's `binomtest(...).proportion_ci(method="wilson")` over a grid, exact at 0 and n; manifest loading rejects every malformed row with its line number; the split is deterministic, disjoint and balanced by genre; excerpts are reproducible, never run past the end, and re-drawn from silence; nearest-rank percentiles; an indexed and a linear library return the same rows; `speed_change` lengths and pitch; reverb RT60 within 10 % by Schroeder integration. Also tested: every scenario definition, every condition, the threshold grid, the test-pool guard (a second run with the same configuration is refused), a changed audio file refused, reproducible CLI results, and the Jamendo script's licence filter, selection and URL (no network). 35 of 35 mutations of the new code are caught. The EV-02 result on a synthetic set is identical on numpy 1.26/scipy 1.11.1 and numpy 2.5/scipy 1.18.1. A smoke run of all 17 scenarios on 30 synthetic songs checked the plumbing only; it is not evidence about real music, and no result file was committed. Deviations, approved with the plan: Phase 10 split into 10a and 10b; `evaluation/scenarios.py` and `evaluation/__main__.py` added; false accepts counted over unknown queries at every length. Spec amendments awaiting owner review: the evaluation CLI runs `git` for the result's commit id ([03](03_TECHNICAL_SPECIFICATION.md) §11); `evaluation/__main__.py` may print ([10](10_CODING_STANDARDS.md) §7); manifest `file` and `genre` columns ([08](08_TESTING_AND_EVALUATION.md) §6.2); EXP-08's spectral-whitening variant is not implemented.

## 4. Dependencies and ordering notes

```
01 ─► 02 ─► 03 ─► 04 ─► 05 ─► 06 ─► 07 ─► 08 ─► 09 ─► 10 ─► 11 ─► 12 ─► 13
                                  └────────────────────▲
                                  (06 provides Fingerprint to 07, 08)
```

- **Config, errors, and models are built in Phase 01** because every later module imports them.
- **Parameters introduced in phases 04–06 use candidate defaults** and a small synthetic smoke check; their *validation* happens in Phase 10 (EXP-01…EXP-08). A parameter change after Phase 10 means rebuilding any library (re-register).
- **Phase 09 needs real data to *calibrate* thresholds, but real data arrives in Phase 10.** Phase 09 therefore implements and tests the decision logic and robustness tooling on synthetic audio and keeps candidate thresholds; Phase 10 calibrates and freezes them (EXP-07).
- **The CLI is built in Phase 08** (not 11) so recognition can be demonstrated and tested before the dashboard exists.
- Phase 11's database migration (schema v2) exercises the migration mechanism built in Phase 07.

## 5. Phases

Common to all phases: work on branch `phase-NN-<slug>`; follow §1; satisfy §1.3. Test IDs refer to [08](08_TESTING_AND_EVALUATION.md) §9.

---

### Phase 01 — Project foundation & architecture

**Objective.** A working, tested, empty-but-correct package skeleton and tooling, plus the shared leaf modules.
**Dependencies.** Specification freeze (§2); environment prerequisites ([03](03_TECHNICAL_SPECIFICATION.md) §6.4).

**Tasks**
1. Pre-flight: `df -h .` (stop if < 3 GB free); `git status`; `git remote -v`; confirm `python3.12` (not the default 3.10); create the venv at `~/.venvs/sonic-fingerprint`; confirm the repo location is not evicting files.
2. `pyproject.toml`, `requirements.txt`, `.gitignore` (ignore `.venv*`, `__pycache__`, `*.sqlite3`, `data/*` except `data/manifests/`, `.DS_Store`, coverage artefacts).
3. Package skeleton exactly as [03](03_TECHNICAL_SPECIFICATION.md) §4 (empty modules with docstrings).
4. Implement `errors.py` (full hierarchy, [07](07_API_AND_MODULE_CONTRACTS.md) §2), `config.py` (all config classes with validation, `config_id`, TOML/env loading), `models.py` (all dataclasses and Protocols, [07](07_API_AND_MODULE_CONTRACTS.md) §3, §5), `logging_utils.py`.
5. Minimal `main.py`/`__main__.py`: `--version`, `--help`.
6. Tooling: ruff and mypy configured; pytest markers; `tests/conftest.py` with `tone`, `write_wav` helpers.
7. Verify dependencies for real: install `.[dev,ui]`; record the resolved versions of numpy, scipy, soundfile, matplotlib, streamlit in [03](03_TECHNICAL_SPECIFICATION.md) §3.2; install the **lowest** allowed versions in a throw-away env and run the tests (OD-08); adjust bounds if needed.

**Deliverables.** Installable package; passing tests; recorded versions.
**Required tests.** T-ARCH-01…04, T-CFG-01…06, import smoke test.
**Acceptance criteria.**
- `pip install -e ".[dev,ui]"` succeeds in the venv.
- `python -c "import sonic_fingerprint; print(sonic_fingerprint.__version__)"` works; `sonic-fingerprint --version` works.
- All required tests pass; `ruff check`, `ruff format --check`, `mypy src` clean.
- Lowest-version install check done and bounds updated if necessary.
- Repository has a meaningful commit (pushed after approval; remote confirmed).
**Definition of done.** §1.3 + the above.

---

### Phase 02 — Audio ingestion & validation

**Objective.** Load audio reliably and reject bad input with clear errors (FR-01, FR-02, FR-03).
**Dependencies.** 01. **Specs.** [04](04_AUDIO_PROCESSING_SPEC.md) §2–§4, §9.

**Tasks.** Implement `load_audio` per the algorithm in [04](04_AUDIO_PROCESSING_SPEC.md) §3.3 (path and `BinaryIO`; content sniffing; SHA-256; header-based duration checks; read-only float32 `(n, ch)`); error classification by stage; message templates; test fixtures that write WAV/FLAC/OGG/MP3 (MP3 written by soundfile when `MP3` is in `available_formats()`, else skip; ffmpeg is not needed); characterisation test for truncated files.
**Deliverables.** `audio/loader.py`, tests.
**Required tests.** T-AUD-01…22.
**Acceptance criteria.**
- WAV, FLAC, OGG (and MP3 when the decoder supports it) load; duration and sample rate are exact.
- Every invalid-input case in [04](04_AUDIO_PROCESSING_SPEC.md) §4 raises its specific exception with the specified message; no raw `LibsndfileError` escapes.
- Mono and stereo are covered; the source file is unchanged.
**Definition of done.** §1.3 + a short demo script showing each error message.

---

### Phase 03 — Audio preprocessing

**Objective.** Canonical mono, fixed-rate, normalised audio (FR-04).
**Dependencies.** 02. **Specs.** [04](04_AUDIO_PROCESSING_SPEC.md) §5–§8, §10–§12.

**Tasks.** `to_mono`, `resample` (gcd-based `resample_poly`), `peak_normalize`, optional high-pass, `preprocess_audio`; produce `PreparedAudio`; free large intermediates.
**Deliverables.** `audio/preprocessing.py`, tests.
**Required tests.** T-PRE-01…16.
**Acceptance criteria.**
- Stereo → mono; 44.1 k and 48 k → 11 025 Hz with the specified lengths; tones keep their frequency; out-of-band tone attenuated ≥ 60 dB.
- Output peak = 1.0; no NaN/Inf; silent input rejected; input arrays unchanged; gain-invariant.
**Definition of done.** §1.3.

---

### Phase 04 — FFT & spectrogram generation

**Objective.** Correct time–frequency representation (FR-05).
**Dependencies.** 03. **Specs.** [05](05_FINGERPRINT_ALGORITHM.md) §3.

**Tasks.** Block-wise `compute_stft_magnitude` (NumPy `rfft`, periodic Hann); `magnitude_to_db` (re max); `compute_spectrogram` with axes; `visualization.plots.plot_waveform` and `plot_spectrogram` (lazy matplotlib); a documented figure for a test signal; validate against the SciPy oracle and a naive DFT.
**Deliverables.** `signal_processing/stft.py`, `visualization/plots.py` (first two functions), tests, one saved example figure (not committed if large).
**Required tests.** T-STFT-01…13, T-VIS-01…02.
**Acceptance criteria.**
- Frame count, shapes, and axes match [05](05_FINGERPRINT_ALGORITHM.md) §3; sine/two-tone/impulse signals give the expected spectra; matches SciPy and naive DFT; block-size independent (bit-exact); gain-invariant dB.
- A spectrogram of a synthetic signal is visualised and inspected by the owner.
**Definition of done.** §1.3.

---

### Phase 05 — Frequency peak detection

**Objective.** A controllable sparse constellation (FR-06).
**Dependencies.** 04. **Specs.** [05](05_FINGERPRINT_ALGORITHM.md) §5.

**Tasks.** `detect_peaks` (crop band → max filter → floor → sort → per-second cap); `PeakSet` with `to_records`; `plot_peaks`; `make_song` (moved forward from Phase 06: the peak tests need music-like input); log/report peak density and cap-binding frequency on synthetic audio.
**Deliverables.** `signal_processing/peaks.py`, `evaluation/synthetic.py`, `experiments/peak_density_report.py`, tests.
**Required tests.** T-PK-01…13, T-VIS-03, T-EV-14…18.
**Acceptance criteria.**
- Tones/two tones/neighbourhood/floor/band/cap behave as specified; output sorted, unique, in range; deterministic; gain-invariant.
- Density is controllable: changing neighbourhood, floor, or cap changes peaks/s in the expected direction (demonstrated with numbers on a synthetic signal).
- Peaks plotted over a spectrogram and reviewed by the owner.
**Definition of done.** §1.3.

---

### Phase 06 — Fingerprint generation & hashing

**Objective.** Compact, deterministic fingerprints (FR-07, FR-08). *Most important algorithmic phase.*
**Dependencies.** 05. **Specs.** [05](05_FINGERPRINT_ALGORITHM.md) §6–§8.

**Tasks.** `pack_hash`/`unpack_hash`/`pack_hashes`; `generate_landmarks` (targets = earliest `fan_out` in zone; canonical sort; de-dup); `Fingerprint` with `to_bytes`/`from_bytes`; `FingerprintGenerator.generate/analyze`; `posting_stats` helper (pure function on arrays) and a hash-statistics report on a synthetic corpus; `plot_landmarks`.
**Deliverables.** `fingerprint/hashing.py`, `fingerprint/generator.py`, `Fingerprint.to_bytes`/`from_bytes`, `evaluation/metrics.posting_stats`, `plot_landmarks`, `experiments/hash_stats_report.py`, tests (`evaluation/synthetic.py` was delivered in Phase 05).
**Required tests.** T-FP-01…17, T-VIS-04.
**Acceptance criteria.**
- Identical audio → identical fingerprints (repeatable); serialisation round trip bit-exact.
- Hash layout, range checks, quantisation, and the worked example match [05](05_FINGERPRINT_ALGORITHM.md) §7; hashes < 2³¹.
- Gain invariance and hop-shift equivariance hold at the specified levels; different synthetic songs share few hashes (T-FP-14: mean < 2 %, every pair < 5 %).
- Collision-style statistics (posting-list lengths, multi-song share) are **measured and reported** on a synthetic corpus.
- Fingerprints generate on several different synthetic songs.
**Definition of done.** §1.3 + printed statistics reviewed by the owner.

---

### Phase 07 — Fingerprint database & indexing

**Objective.** Persistent, indexed, atomic storage (FR-09, FR-10, FR-11, FR-22).
**Dependencies.** 06. **Specs.** [06](06_DATABASE_DESIGN.md).

**Tasks.** Migration runner and `001_initial.sql`; `FingerprintRepository` (open, config guard, `add_song` transaction, `remove_song`, `lookup`, `lookup_linear`, `get_*`, `list_songs`, `find_by_sha256`, `stats`, `verify_integrity`); duplicate detection (`DuplicateSongError`; the `on_duplicate` policy is applied by `Recognizer`, Phase 08); chunking; `LinearScanIndex`.
**Deliverables.** `database/schema.py`, `database/repository.py`, `database/migrations/001_initial.sql` (package data), tests, `experiments/db_lookup_report.py`.
**Required tests.** T-DB-01…14, 16…20.
**Acceptance criteria.**
- Songs register; fingerprints persist across restarts; duplicates handled per policy; remove cascades.
- A failure during registration leaves no partial data (T-DB-08).
- Lookup uses the covering index (T-DB-12) and equals brute force; indexed equals linear.
- Config/schema guards work; integrity check detects a deliberately broken count.
**Definition of done.** §1.3.

---

### Phase 08 — Song matching engine (+ CLI)

**Objective.** Identify an unknown clip (FR-12, FR-13, FR-18).
**Dependencies.** 06, 07. **Specs.** [05](05_FINGERPRINT_ALGORITHM.md) §9–§10, [07](07_API_AND_MODULE_CONTRACTS.md) §8–§10.

**Tasks.** `InMemoryIndex`; `SongMatcher` (lookup, pairing, windowed vote, rank, diagnostics, first implementation of the status rule in [05](05_FINGERPRINT_ALGORITHM.md) §10); `Recognizer` facade with per-stage timing and the `on_duplicate` policy ([06](06_DATABASE_DESIGN.md) §7); CLI commands `register`, `identify`, `list`, `remove`, `stats`, `verify` with exit codes; end-to-end tests on a synthetic corpus.
**Deliverables.** `matching/matcher.py`, `engine.py`, `main.py`, tests.
**Required tests.** T-MT-01…06, 08, 12…16; T-E2E-01, 02, 04, 05.
**Acceptance criteria.**
- A known synthetic song is identified from an exact clip and from excerpts starting at arbitrary samples; offset within ±1 frame.
- Library persists; a fresh process identifies correctly.
- Results are identical for the in-memory index and the repository.
- Diagnostics (votes, runner-up, ratio, offset, timings) are returned.
- The owner can run `register` and `identify` from the CLI on synthetic WAVs.
**Definition of done.** §1.3 + CLI demo.

---

### Phase 09 — Confidence scoring & robustness

**Objective.** Distinguish strong, weak, and no match; reject unknown audio; measure robustness (FR-14, FR-15).
**Dependencies.** 08. **Specs.** [05](05_FINGERPRINT_ALGORITHM.md) §10–§11; [08](08_TESTING_AND_EVALUATION.md) §7.

**Tasks.** Harden the decision rule and confidence formula; tests at every boundary; `evaluation/augment.py` (noise, gain, crop, band-pass; ffmpeg re-encode if available); robustness suite on a synthetic corpus (noise levels, gain, short clips, band-limit); unknown-clip rejection tests; review diagnostics for usefulness; record candidate-threshold behaviour on synthetic data (do **not** present as calibrated).
**Deliverables.** `evaluation/augment.py`, decision-logic tests, robustness report on synthetic data.
**Required tests.** T-MT-07, 09, 10, 11; T-EV-03…06, 10; T-E2E-03, 06.
**Acceptance criteria.**
- Strong, weak, and no-match are distinguishable and boundary-tested; `best is None` for `NO_MATCH`.
- Unknown synthetic clips are rejected at the candidate thresholds; the near-duplicate case yields `ambiguous_candidates`.
- Robustness measured across controlled conditions (noise, gain, length, band-limit) with results written to a file; the report states they are **synthetic**.
- `confidence_score` is documented everywhere as uncalibrated.
**Definition of done.** §1.3.

---

### Phase 10 — Evaluation & benchmarking

**Objective.** Measure whether it actually works, on licensed real audio, reproducibly (FR-16, FR-17).
**Dependencies.** 09. **Specs.** [08](08_TESTING_AND_EVALUATION.md) §4–§8; [05](05_FINGERPRINT_ALGORITHM.md) §13.

Split (owner-approved, 2027-01-01) into two halves of five commits each, because only the second needs real music:

#### Phase 10a — Evaluation tooling

**Tasks.**
1. Add `reverb` and `speed_change` to `evaluation/augment.py` (deferred from Phase 09).
2. Implement `evaluation/dataset.py` (manifest validation, file check, seeded split, query generation), the accuracy part of `metrics.py` (outcomes, Wilson intervals, top-k, offset error, latency percentiles, hit statistics), `benchmark.py` (timing, index parity, environment), `scenarios.py` (EV-01…08, EXP-01…09 as data, the runner, the EXP-07 threshold grid) and the `python -m sonic_fingerprint.evaluation` command line with result-file writing ([07](07_API_AND_MODULE_CONTRACTS.md) §4.9–§4.12).
3. Write the Jamendo download script `experiments/fetch_jamendo.py` (OD-07); it needs the owner's client id and runs in 10b.

**Deliverables.** The evaluation package and command line, the download script, contracts in 07, specification updates in 08.
**Required tests.** T-EV-01, 02, 07, 08, 09, 11, 12, 13, 19 (+ all earlier tests still pass).
**Acceptance criteria.**
- Every scenario runs end to end on a manifest of generated songs; a re-run reproduces every accuracy number exactly.
- Metrics are hand-checked on small examples; Wilson intervals match an independent implementation.
- Indexed and linear lookups return identical rows on a built library.
- The test pool is refused a second run per configuration.
**Definition of done.** §1.3 + owner review.

#### Phase 10b — Real-music evaluation

**Tasks.**
1. Run `experiments/fetch_jamendo.py` (OD-07, Jamendo): record every track's licence; commit `data/manifests/tracks.csv`; keep audio outside iCloud; verify checksums.
2. Run EXP-01…EXP-08 on the **dev** pool (OAT + one joint confirmation); close each with a result file and an ADR entry; calibrate thresholds (EXP-07); freeze parameters.
3. Rebuild libraries with frozen parameters; run EV-01…EV-08 on **dev**, then **test exactly once**.
4. Benchmark indexed vs linear lookup and latency (EXP-09 / EV-08); fill measured values into the size/latency estimates.
5. Draft `docs/limitations.md` and `docs/evaluation-results.md` from result files.

**Deliverables.** Manifest, `experiments/results/*.json`, ADR updates, draft results and limitations docs.
**Required tests.** All earlier tests still pass; `realdata` checks of the manifest.
**Acceptance criteria.**
- Dataset documented with sources and licences; results reproduce from a documented command (same numbers on re-run).
- Metrics computed per [08](08_TESTING_AND_EVALUATION.md) §4 with confidence intervals.
- Indexed and linear scan return identical hits; the speed-up at each library size is reported.
- Provisional acceptance criteria AC-03…AC-07 each marked pass/fail **with the measured value**; failures documented, not hidden.
- Performance limitations documented.
**Definition of done.** §1.3 + owner review of the results.

---

### Phase 11 — Application interface

**Objective.** A usable dashboard on top of the unchanged engine (FR-19, FR-20, FR-21).
**Dependencies.** 09 (10 preferred, for real demo data). **Specs.** [02](02_SYSTEM_ARCHITECTURE.md) §5; [07](07_API_AND_MODULE_CONTRACTS.md) §9, §11.

**Tasks.** Decide OD-01 (microphone capture). Migration `002_recognition_log.sql`; `append_recognition_log`, `recognition_history`; `app/streamlit_app.py` with four sections (Identify Song, Song Library, Fingerprint Explorer, System Analytics); upload size cap; `st.error` mapping; per-session `Recognizer`; remaining plot functions; `AppTest` tests; screenshots for the README.
**Deliverables.** `app/streamlit_app.py`, migration, tests, screenshots.
**Required tests.** T-DB-15; T-UI-01…05; T-VIS-01…04 still pass.
**Acceptance criteria.**
- Upload works; recognition results and diagnostics display correctly; `NO_MATCH` shows "not recognised", not a song name.
- Library management (register, list, remove) works and the database stays consistent.
- Explorer shows waveform, spectrogram, peaks, and landmarks.
- Analytics shows song and fingerprint counts, recognition history, and latency.
- Errors are handled in the UI; no change to `sonic_fingerprint` was needed for UI reasons (else justify).
**Definition of done.** §1.3 + live demonstration.

---

### Phase 12 — Testing, optimisation & reliability

**Objective.** Raise quality, performance, and robustness of the engineering (NFR-02, 03, 07, 08).
**Dependencies.** 11. **Specs.** [10](10_CODING_STANDARDS.md) §8; [06](06_DATABASE_DESIGN.md) §9–§10.

**Tasks.** Coverage review against NFR-07 thresholds and close gaps (error paths first); T-PERF-01 memory test; **profile before optimising** (cProfile / `time` per stage) and optimise only measured bottlenecks (NumPy vectorisation of landmark generation, batch inserts, avoiding recomputation); measure cross-platform fingerprint agreement if a Linux environment is available (OD-06); decide OD-03/OD-04 with data; GitHub Actions CI (Ubuntu + macOS × 3.11/3.12/3.13); data-integrity review (transactions, config guard, migrations); dependency audit.
**Deliverables.** CI workflow, coverage report, profiling notes, optimisations with before/after numbers.
**Required tests.** T-PERF-01; the full suite on all CI targets.
**Acceptance criteria.**
- Critical and integration tests pass in CI on all targets.
- Coverage meets NFR-07.
- Performance measured against NFR-02 with before/after for each optimisation; no optimisation without a profile.
- No known critical data-integrity problem remains (list reviewed).
**Definition of done.** §1.3 + CI green.

---

### Phase 13 — Documentation, release & publication

**Objective.** A professional, honest, public repository and a tagged release.
**Dependencies.** 12.

**Tasks.** Finalise `README.md` (what it is, how it works, architecture, pipeline, algorithm summary, install, usage, **measured** results, screenshots, limitations); `CHANGELOG.md`, `CONTRIBUTING.md`; `docs/limitations.md` and `docs/evaluation-results.md` generated from result files; **sync the numbered spec documents with what was actually built** (statuses → Frozen/Accepted; remove "draft"); `requirements-lock.txt`; version bump; clean git history review; tag `v0.1.0`; GitHub release with notes; final demonstration.
**Deliverables.** As listed; release page.
**Required tests.** Full suite + a fresh-clone install test (`pip install .`, run CLI on synthetic audio).
**Acceptance criteria.**
- Every implemented feature is documented; every number in the README cites a result file.
- Tests pass; CI green; fresh-clone install works.
- Git history is meaningful; changes pushed; `v0.1.0` tagged and released.
- The application is demonstrated end to end.
**Definition of done.** Project acceptance criteria AC-01…AC-10 ([01](01_PROJECT_REQUIREMENTS.md) §8) each marked with evidence.

## 6. Traceability: requirements → phases → tests

| Requirement | Phase | Verified by |
|---|---|---|
| FR-01 | 02 | T-AUD-01…06, 13, 14 |
| FR-02 | 02 | T-AUD-01…03 |
| FR-03 | 02 | T-AUD-07…12, 15…17, 22; T-PRE-11 |
| FR-04 | 03 | T-PRE-01…16 |
| FR-05 | 04 | T-STFT-01…13 |
| FR-06 | 05 | T-PK-01…13 |
| FR-07 | 06 | T-FP-01…10, 12…17 |
| FR-08 | 06 | T-FP-11 |
| FR-09 | 07 | T-DB-02, 03, 05, 06, 09, 18 |
| FR-10 | 07 | T-DB-04, 10…13, 17, 20 |
| FR-11 | 07 | T-DB-07 |
| FR-12 | 08 | T-MT-01…06, 08, 12…16; T-E2E-01, 02 |
| FR-13 | 08 | T-MT-03, 04; T-E2E-01 |
| FR-14 | 09 | T-MT-07, 09…11; T-E2E-03 |
| FR-15 | 09 | T-EV-03…06, 10; T-E2E-06 |
| FR-16 | 10 | T-EV-01, 02, 07…09, 11 |
| FR-17 | 10 | T-EV-12; T-DB-13 |
| FR-18 | 08 | T-E2E-04, 05 |
| FR-19 | 04, 11 | T-VIS-01…04; T-UI-03 |
| FR-20 | 11 | T-UI-01…05 |
| FR-21 | 11 | T-DB-15; T-UI-05 |
| FR-22 | 07 | T-DB-16 |
| NFR-01 | 04–06 | T-STFT-12, T-PK-11, T-FP-10 |
| NFR-02 | 10, 12 | benchmark result files |
| NFR-03 | 12 | T-PERF-01 |
| NFR-04 | 01 | T-ARCH-01, 02 |
| NFR-05 | all | code review (no network calls); no network dependency in tests |
| NFR-06 | 10 | T-EV-07…09; result-file schema |
| NFR-07 | 01, 12 | ruff, mypy, coverage in CI |
| NFR-08 | 07 | T-DB-08, 09, 14, 16 |
| NFR-09 | 10 | T-EV-09; manifest review |
| NFR-10 | 12 | CI matrix |
| NFR-11 | 01, 08 | T-ARCH-04; T-MT-14 |
| NFR-12 | 13 | documentation review against result files |
