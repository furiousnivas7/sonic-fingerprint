# 03 — Technical Specification

| | |
|---|---|
| **Document ID** | SF-03 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | [01](01_PROJECT_REQUIREMENTS.md) |
| **Defines** | Technology stack, environment, packaging, configuration, logging, installation |

---

## 1. Technology stack

| Area | Choice | Role | Required? |
|---|---|---|---|
| Language | Python 3.11+ | Everything | Core |
| Numerical computation | NumPy | Arrays, FFT, vectorised peak/hash/vote logic | Core |
| Signal processing | SciPy | `signal.resample_poly` (resampling), `ndimage.maximum_filter` (peak neighbourhoods); `signal.stft` as a **test oracle** only | Core |
| Audio I/O | SoundFile (bundles libsndfile) | WAV, FLAC, OGG, MP3 decoding | Core |
| Database | `sqlite3` (standard library) | Fingerprint store and index | Core |
| Configuration | `dataclasses`, `tomllib` (standard library) | Typed config, optional TOML file | Core |
| Visualisation | Matplotlib | Waveform, spectrogram, peaks, landmarks | Extra `viz` |
| Interface | Streamlit | Dashboard | Extra `ui` |
| Testing | pytest, pytest-cov | Tests and coverage | Extra `dev` |
| Lint / format | ruff | Lint and format | Extra `dev` |
| Type checking | mypy | `--strict` on `src` | Extra `dev` |
| Version control | Git + GitHub | History, CI | — |
| FFmpeg | **Optional, tests only** | Re-encode test audio (MP3 bitrate robustness). **Not** an engine dependency. | Optional |

**Rule:** a new runtime dependency requires an ADR ([11](11_ARCHITECTURE_DECISIONS.md)). The core install is exactly NumPy + SciPy + SoundFile.

## 2. Python version policy

- Minimum **3.11** (needed for `tomllib` and modern typing). Tested on 3.11, 3.12, 3.13. Development default: **3.12**.
- Packaging metadata: `requires-python = ">=3.11"`.
- This machine's default `python3` is 3.10 and **must not be used**. Homebrew provides `python3.11`, `python3.12`, `python3.13` in `/opt/homebrew/bin`.

## 3. Dependencies and version constraints

### 3.1 Constraints

| Package | Constraint | Group |
|---|---|---|
| numpy | `>=1.26` | core |
| scipy | `>=1.11.1` | core |
| soundfile | `>=0.12.1` | core |
| matplotlib | `>=3.8` | `viz` |
| streamlit | `>=1.40` | `ui` (includes `viz`) |
| pytest | `>=8` | `dev` |
| pytest-cov | `>=5` | `dev` |
| ruff | `>=0.6` | `dev` |
| mypy | `>=1.11` | `dev` |

**Status of these bounds (Phase 01, OD-08 partly closed).** The lowest allowed versions of numpy, scipy, soundfile, matplotlib, and streamlit (with pytest 8.0.0 and pytest-cov 5.0.0) were installed in a throw-away environment on **Python 3.11.13, macOS arm64** (numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1 with libsndfile 1.2.0, matplotlib 3.8.0, streamlit 1.40.0) and the Phase 01 suite passed (205 tests); `MP3` was in `soundfile.available_formats()`. One bound was changed: scipy 1.11.0 is a **yanked** release on PyPI (reason given: "License Violation"), so the bound is `>=1.11.1`. **Limits of this check:** Phase 01 code calls almost nothing in these libraries, so it shows the lower bounds install and import together, not that later code behaves identically on them. Every phase that first uses a library function (`resample_poly` in 03, `maximum_filter` in 05, `soundfile` decoding in 02, Matplotlib in 04, Streamlit in 11) must re-run its tests in the lowest-version environment before closing OD-08. The dev-tool bounds (`ruff>=0.6`, `mypy>=1.11`) were **not** tested at their minimums; only the latest versions were used. On Python 3.12 the lowest installable scipy is 1.11.2 (first release with 3.12 wheels), so the lowest-version check must use Python 3.11. **Phase 02 (soundfile decoding):** the full suite (251 tests) passed on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, and soundfile 0.12.1 (libsndfile 1.2.0), including MP3 writing and decoding and file-object input; no skips. **Phase 03 (`resample_poly`, `butter`, `sosfiltfilt`):** the full suite (311 tests) passed on Python 3.11.13 with numpy 1.26.0 and scipy 1.11.1; the measured resampling attenuation and transition-band figures in [04](04_AUDIO_PROCESSING_SPEC.md) §6 are identical to scipy 1.18.1; no skips. **Phase 04 (NumPy FFT, `get_window`, Matplotlib):** the full suite (361 tests) passed on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, and **matplotlib 3.8.0**, no skips; the example figure renders. `compute_spectrogram` output is bit-identical to numpy 2.5.5 ([05](05_FINGERPRINT_ALGORITHM.md) §3.4). One warning, from matplotlib 3.8.0 itself: it calls `pyparsing`'s deprecated `enablePackrat`, which current pyparsing flags; it is harmless and absent with current matplotlib. **Phase 05 (`scipy.ndimage.maximum_filter`, `numpy.random.default_rng`):** the full suite (411 tests) passed on Python 3.11.13 with numpy 1.26.0 and scipy 1.11.1, no skips, the same single matplotlib warning. Synthetic songs and the `PeakSet`s of two songs and of seeded noise are bit-identical to numpy 2.5.5 / scipy 1.18.1, and the density report prints the same figures ([05](05_FINGERPRINT_ALGORITHM.md) §5.5 notes). **Phase 06 (`numpy.savez`/`numpy.load` archives, `numpy.percentile(method="inverted_cdf")`, matplotlib `LineCollection`):** the full suite (511 tests) passed on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, no skips, the same single matplotlib warning. Fingerprints of five fixed inputs (synthetic songs at 11 025, 22 050 stereo, and 44 100 Hz, and seeded noise) are bit-identical to numpy 2.5.5 / scipy 1.18.1, archives written by either version decode exactly in the other, and the hash report prints the same figures. Streamlit was not installed for this run (nothing imports it before Phase 11). **Phase 07 (`sqlite3`, `importlib.resources` package data):** the full suite (614 tests) passed on Python 3.11.13 with numpy 1.26.0, scipy 1.11.1, soundfile 0.12.1, and matplotlib 3.8.0, no skips, the same single matplotlib warning; a wheel built from the tree contains `database/migrations/001_initial.sql` and `py.typed`. **Limit:** both interpreters here link SQLite 3.55.0, so older SQLite libraries are untested. The schema uses long-standing features only (WAL, `NOT INDEXED`, `PRAGMA user_version`, `sqlite_master`, the online backup API); `sqlite3.Error.sqlite_errorcode` and the `SQLITE_CONSTRAINT_UNIQUE` constant need Python 3.11, which `requires-python` already demands.

### 3.2 Versions observed during specification

*At specification time* a throw-away environment on Python 3.12, macOS arm64 resolved `numpy 2.5.5` and `soundfile 0.14.0` (libsndfile 1.2.2); `soundfile.available_formats()` listed `MP3`, `OGG`, and `FLAC`, and `soundfile.LibsndfileError` existed. SciPy, Matplotlib, and Streamlit could not be installed then (the disk filled, §6.4).

*Phase 01 resolution* (`pip install -e ".[dev,ui]"` on **Python 3.12.16, macOS arm64**, 2026-12-23):

| Package | Resolved version |
|---|---|
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| soundfile | 0.14.0 (libsndfile 1.2.2; formats WAV, FLAC, OGG, MP3 all available) |
| matplotlib | 3.11.2 |
| streamlit | 1.69.0 |
| pytest / pytest-cov | 9.2.0 / 7.1.0 |
| ruff / mypy | 0.17.8 / 2.5.0 |

The virtual environment is about 680 MB (the §6.4 estimate of 1–1.5 GB was high). Two tool behaviours worth knowing: `ruff >= 0.17` also reformats Python code blocks inside Markdown files, so `pyproject.toml` excludes `*.md` to keep these specifications untouched; and `setuptools` now deprecates the table form of `license`, so the skeleton in §5 uses the SPDX string form.

### 3.3 Lock file

`pyproject.toml` holds ranges (the source of truth for installation). For reproducible evaluation, Phase 10 records the exact versions used in every result file, and Phase 13 commits `requirements-lock.txt` (output of `pip freeze` from the release environment).

`requirements.txt` contains a single line, `-e .[dev,ui]`, so that `pip install -r requirements.txt` works without duplicating dependency lists.

## 4. Repository layout

This extends the layout proposed in the project blueprint. Additions are marked **(+)**.

```
sonic-fingerprint/
├── README.md
├── CLAUDE.md                       persistent instructions for Claude Code
├── LICENSE                         MIT (exists)
├── CHANGELOG.md                    (Phase 13)
├── CONTRIBUTING.md                 (Phase 13)
├── pyproject.toml
├── requirements.txt                "-e .[dev,ui]"
├── requirements-lock.txt           (Phase 13)
├── .gitignore
├── .github/workflows/ci.yml        (+, Phase 12)
│
├── src/sonic_fingerprint/
│   ├── __init__.py                 exposes __version__ and the public API
│   ├── __main__.py                 (+) enables `python -m sonic_fingerprint`
│   ├── main.py                     CLI entry point
│   ├── config.py                   (+) frozen config dataclasses, TOML loading
│   ├── errors.py                   (+) exception hierarchy
│   ├── models.py                   (+) shared immutable data types
│   ├── engine.py                   (+) Recognizer facade (UI-independent)
│   ├── logging_utils.py            (+) CLI/app logging setup (library never configures logging)
│   ├── audio/
│   │   ├── loader.py
│   │   └── preprocessing.py
│   ├── signal_processing/
│   │   ├── stft.py
│   │   └── peaks.py
│   ├── fingerprint/
│   │   ├── generator.py
│   │   └── hashing.py
│   ├── database/
│   │   ├── repository.py
│   │   ├── schema.py               (+) DDL helpers, version constant
│   │   └── migrations/             (+) 001_initial.sql, 002_recognition_log.sql
│   ├── matching/
│   │   └── matcher.py
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── augment.py              (+) noise, gain, crop, band-limit, re-encode
│   │   ├── synthetic.py            (+) deterministic synthetic "songs" for tests
│   │   ├── dataset.py              (+) manifest loading, split, query generation
│   │   └── benchmark.py            (+) latency and scaling benchmarks
│   └── visualization/
│       └── plots.py                (+) lazy-imports matplotlib
│
├── app/
│   └── streamlit_app.py            (+) dashboard; imports sonic_fingerprint, never imported by it
├── tests/                          mirrors src layout; see 08
├── data/                           git-ignored except manifests (see §6.4: keep large data outside iCloud)
│   ├── reference/
│   ├── queries/
│   └── manifests/                  committed: track list, licences, SHA-256
├── experiments/                    experiment scripts and committed result JSON
└── docs/                           this specification pack
```

(`__init__.py` files exist in every package directory.)

## 5. `pyproject.toml` specification

The implementer creates this file in Phase 01. Illustrative skeleton (versions per §3.1):

```toml
[build-system]
requires = ["setuptools>=77"]          # >=77 for the SPDX `license` string
build-backend = "setuptools.build_meta"

[project]
name = "sonic-fingerprint"
version = "0.0.0"                      # bumped at release; single source: this field
description = "Audio identification engine using landmark-based fingerprinting"
readme = "README.md"
requires-python = ">=3.11"
license = "MIT"
license-files = ["LICENSE"]
dependencies = ["numpy>=1.26", "scipy>=1.11.1", "soundfile>=0.12.1"]

[project.optional-dependencies]
viz = ["matplotlib>=3.8"]
ui  = ["streamlit>=1.40", "matplotlib>=3.8"]
dev = ["pytest>=8", "pytest-cov>=5", "ruff>=0.6", "mypy>=1.11"]

[project.scripts]
sonic-fingerprint = "sonic_fingerprint.main:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.setuptools.package-data]
sonic_fingerprint = ["py.typed"]       # PEP 561 marker (Phase 03): type checkers read the hints

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers"
markers = [
  "slow: takes more than ~5 s",
  "realdata: needs the external evaluation dataset; skipped when absent",
  "ffmpeg: needs the ffmpeg binary; skipped when absent",
  "integration: crosses module boundaries",
]

[tool.ruff]
line-length = 100
target-version = "py311"
extend-exclude = ["*.md"]              # ruff >= 0.17 would reformat code blocks in these specs

[tool.mypy]
strict = true
python_version = "3.11"

[[tool.mypy.overrides]]                # these ship no type information (Phase 02, 03)
module = ["soundfile", "scipy", "scipy.*"]
ignore_missing_imports = true

[tool.coverage.run]
source = ["sonic_fingerprint"]
```

Ruff rule selection and docstring convention are in [10](10_CODING_STANDARDS.md) §3.

## 6. Development environment

### 6.1 Setup (macOS)

The virtual environment is created **outside** the repository (see §6.4):

```bash
cd sonic-fingerprint
df -h .                                            # stop if < 3 GB free (§6.4)
/opt/homebrew/bin/python3.12 -m venv ~/.venvs/sonic-fingerprint
source ~/.venvs/sonic-fingerprint/bin/activate
python --version                                   # must print 3.12.x
pip install --upgrade pip
pip install -e ".[dev,ui]"
```

### 6.2 Daily commands

| Task | Command |
|---|---|
| Fast tests | `pytest -m "not slow and not realdata and not ffmpeg"` |
| All tests | `pytest` |
| With coverage | `pytest --cov=sonic_fingerprint --cov-report=term-missing` |
| Lint | `ruff check .` |
| Format check | `ruff format --check .` |
| Types | `mypy src` |
| Full local gate | `ruff check . && ruff format --check . && mypy src && pytest -m "not realdata"` |
| CLI | `sonic-fingerprint --help` (or `python -m sonic_fingerprint --help`) |
| Dashboard | `streamlit run app/streamlit_app.py` |

### 6.3 Continuous integration (Phase 12)

GitHub Actions: Ubuntu and macOS runners × Python 3.11/3.12/3.13; steps = install `.[dev]`, ruff, mypy, pytest (`not realdata`). `realdata` tests run locally only.

### 6.4 Environment hazards observed during specification

**1. Disk space.** The development machine's volume was ~100 % full during specification (a full dependency install failed with `No space left on device`). Approximate needs the owner must provision **before Phase 01**:

| Item | Approx. size |
|---|---|
| Virtual environment with `.[dev,ui]` (NumPy, SciPy, Matplotlib, Streamlit and its dependencies) | 1–1.5 GB (estimate; not measured because the install failed) |
| Real evaluation dataset (≈ 400 full-length Jamendo MP3s, OD-07; Phase 10) | 3–4 GB (estimate: ~4 min at VBR MP3) |
| Evaluation work folder (one library at a time, deleted after each run) | ≤ 0.5 GB (estimate) |
| Synthetic test corpus | generated on demand; negligible |
| SQLite library, 500 songs × ~200 s | ≈ 0.5 GB (estimate; [06](06_DATABASE_DESIGN.md) §9) |

**Recommendation: ≥ 5 GB free.** Phase 01 starts with `df -h .` and **stops and reports** if free space is below 3 GB.

**2. iCloud "Desktop & Documents" synchronisation.** *Resolved for the repository on 2026-12-24 (OD-09): it now lives at `~/dev/sonic-fingerprint`, outside iCloud. The rules below still apply to anything placed under `~/Documents` or `~/Desktop`.* The repository path was under `~/Documents`, which iCloud Drive synchronises. When the disk filled, macOS evicted files in the repository (`LICENSE` and newly written documents) to cloud-only "dataless" placeholders; reads then hung or timed out. A file in this state shows `compressed,dataless` in `ls -lO` and `blocks=0` in `stat`. Consequences and rules:

| Item | Rule |
|---|---|
| Virtual environment | Outside the repo and outside iCloud-managed folders: `~/.venvs/sonic-fingerprint`. Never `.venv` inside the repo. |
| SQLite library | A live SQLite database must not sit in an iCloud-synced folder (eviction or sync can corrupt it). Set `SONIC_FP_DB` (or `--db`) to a path outside `~/Documents`, e.g. `~/sonic-fingerprint-data/library.sqlite3`. The default `data/library.sqlite3` is for CI/Linux only. |
| Evaluation dataset and results | Outside iCloud-managed folders, e.g. `~/sonic-fingerprint-data/`; passed with `--data-dir`. Only **manifests** (small text) are committed in the repo. |
| Source code and docs | May live in the repo, but commit often: a committed file is also protected by `.git`. If a read hangs on a `dataless` file, **stop** and report; do not retry in a loop. |
| Preferred remedy | Move the repository to a non-iCloud location (e.g. `~/dev/sonic-fingerprint`) or disable "Desktop & Documents" sync. That is the owner's decision; the implementer must raise it, not act on it. **Done 2026-12-24:** after iCloud evicted 238 of 241 files in `.git/objects` and `git push` failed with `mmap failed: Operation timed out`, the repository was copied (every file read in full) to `~/dev/sonic-fingerprint`, verified with `git fsck --full`, and pushed from there; the virtual environment was re-pointed with `pip install -e`. |

### 6.5 Environment variables

| Variable | Meaning |
|---|---|
| `SONIC_FP_DB` | Library database path (overrides `LibraryConfig.db_path`) |
| `SONIC_FP_LOG_LEVEL` | Logging level name |

## 7. Configuration management

### 7.1 Principles

1. All tunable values live in **frozen dataclasses** in `config.py`. No parameter appears as a bare literal elsewhere ([10](10_CODING_STANDARDS.md) §4).
2. Parameters that change the fingerprint (`FingerprintConfig`) are separated from those that do not (`AudioConfig`, `MatchingConfig`, `LibraryConfig`). Only `FingerprintConfig` is stored in, and checked against, the database.
3. Defaults are the *candidate* values in [05](05_FINGERPRINT_ALGORITHM.md) §12. They may change only through the experiment process ([05](05_FINGERPRINT_ALGORITHM.md) §13) and an ADR.
4. Validation happens in `__post_init__`; invalid values raise `ConfigurationError` with the offending field named.

### 7.2 Classes (field defaults are normative; rationale in the cited sections)

| Class | Fields (default) | Specified in |
|---|---|---|
| `AudioConfig` | `min_duration_s=1.0`, `max_duration_s=600.0`, `min_peak_amplitude=1e-4` | [04](04_AUDIO_PROCESSING_SPEC.md) §10 |
| `FingerprintConfig` | `sample_rate=8000`, `highpass_hz=100.0`, `n_fft=1024`, `hop_length=128`, `window="hann"`, `log_epsilon=1e-10`, `peak_neighborhood_bins=11`, `peak_neighborhood_frames=21`, `peak_floor_db=-60.0`, `peak_min_hz=50.0`, `peak_max_hz=3600.0`, `max_peaks_per_second=15`, `fan_out=5`, `target_dt_min_frames=1`, `target_dt_max_frames=127`, `freq_quant_bins=1`, `dt_quant_frames=2`, `freq_bits=9`, `dt_bits=7` (frozen in Phase 10b; candidate values in the register) | [05](05_FINGERPRINT_ALGORITHM.md) §12 |
| `MatchingConfig` | `offset_tolerance_frames=2`, `min_votes=20`, `strong_votes=50`, `min_ratio=2.0`, `top_k=5` | [05](05_FINGERPRINT_ALGORITHM.md) §10 |
| `LibraryConfig` | `db_path="data/library.sqlite3"`, `min_reference_landmarks=100`, `on_duplicate="error"`, `lookup_chunk_size=900`, `insert_chunk_size=50000`, `backup_before_migrate=True` | [06](06_DATABASE_DESIGN.md) |
| `EngineConfig` | `audio`, `fingerprint`, `matching`, `library` (instances of the above) | this document |

`FingerprintConfig` additionally provides `config_id` — the first 16 hex characters of the SHA-256 of its canonical JSON (sorted keys, no whitespace, `None` as `null`) — and derived read-only properties (`n_bins`, `bin_hz`, `frame_seconds`, `min_bin`, `max_bin`).

### 7.3 Sources and precedence

Highest precedence first:

1. Explicit arguments (CLI flags, function arguments)
2. Environment variables (§6.5)
3. TOML file given by `--config PATH` (sections `[audio]`, `[fingerprint]`, `[matching]`, `[library]`)
4. Dataclass defaults

Unknown keys in a TOML file raise `ConfigurationError` (typos must not pass silently).

TOML has no `null`. In a TOML file, `highpass_hz = 0` (or `0.0`) therefore means `None`, no high-pass filter; this gives the same `config_id` as `None`. Any other value, including `false`, is validated as a cut-off. The rule applies to the file only; explicit arguments pass `None` (added in Phase 10b, when the default became 100 Hz).

## 8. Logging

| Rule | Specification |
|---|---|
| Library | Every module uses `log = logging.getLogger(__name__)`. The library **never** calls `basicConfig`, adds handlers, or prints. |
| Application | The CLI and dashboard configure logging once through `logging_utils.setup_logging(level)`. Format: `%(asctime)s %(levelname)-7s %(name)s: %(message)s`. |
| Levels | `DEBUG`: per-stage sizes and timings. `INFO`: song registered/removed, identification outcome, migrations applied. `WARNING`: recoverable oddities (header/decoded frame mismatch, duplicate title+artist, config fallback). `ERROR`: operation failed (just before raising or reporting). |
| Content | Never log raw audio, full hash arrays, or full absolute home paths at INFO or above. Log counts, durations, ids, and file *names*. |
| Default level | `WARNING` for the CLI; `INFO` for the dashboard; overridden by `SONIC_FP_LOG_LEVEL` or `--log-level`. |

## 9. Error handling

Summary (full hierarchy and message templates in [07](07_API_AND_MODULE_CONTRACTS.md) §2 and [04](04_AUDIO_PROCESSING_SPEC.md) §9):

- One base class, `SonicFingerprintError`. Every expected failure is a subclass.
- Library code raises specific exceptions; it never returns error codes and never swallows exceptions silently.
- Third-party exceptions (`soundfile.LibsndfileError`, `sqlite3.Error`) are caught at the module boundary and re-raised as our exceptions with `raise … from exc`.
- The CLI maps `SonicFingerprintError` to a one-line message on stderr and a non-zero exit code; the dashboard maps it to `st.error`. Unexpected exceptions (programming errors) propagate with their traceback.

## 10. Installation procedure

### 10.1 Users

```bash
python3.12 -m venv ~/.venvs/sonic-fingerprint && source ~/.venvs/sonic-fingerprint/bin/activate
pip install ".[ui]"                    # or "." for engine + CLI only
sonic-fingerprint --help
```

### 10.2 Developers

See §6.1. Verify with `pytest -m "not slow and not realdata and not ffmpeg"`.

### 10.3 Verification of the install

`python -c "import sonic_fingerprint, soundfile; print(sonic_fingerprint.__version__, soundfile.__libsndfile_version__)"` must succeed. `soundfile.available_formats()` should include `MP3` (libsndfile ≥ 1.1.0). If `MP3` is absent, MP3 loading raises `UnsupportedFormatError` with an upgrade hint; all other formats still work.

## 11. Security notes

- All SQL uses bound parameters; no SQL is built from user text.
- No `pickle`, `eval`, or `exec` on any data. Fingerprints are serialised with `numpy.savez` holding no object arrays, and read with `numpy.load(allow_pickle=False)` ([05](05_FINGERPRINT_ALGORITHM.md) §8).
- Uploaded files in the dashboard are size-capped (default 50 MB) and handled as in-memory binary objects, never written under their user-supplied name.
- File paths from users are resolved with `pathlib` and never used to construct shell commands. The only subprocess uses permitted are the optional `ffmpeg` call in `evaluation/augment.py` and, from Phase 10, `git rev-parse` / `git status --porcelain` in the evaluation command line (`evaluation/__main__.py`), which records the commit and `dirty` flag that every result file needs ([08](08_TESTING_AND_EVALUATION.md) §8). Both are invoked with an argument list and a time limit (never `shell=True`); a missing `git` gives `git_sha: "unknown"`, `dirty: null`. The package uses no `platform` call that may start a process (for example `platform.processor()`).
