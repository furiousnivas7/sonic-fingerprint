# Sonic Fingerprint

> An audio identification engine built from the ground up with digital signal processing, landmark-based fingerprinting, and indexed hash matching — a simplified, transparent re-implementation of the approach described in *An Industrial-Strength Audio Search Algorithm* (Wang, ISMIR 2003).

**Status: specification complete; Phases 01–09 (foundation, audio loading, preprocessing, spectrogram, peak detection, fingerprint generation and hashing, fingerprint database, matching engine and command line, decision-rule tests and robustness tooling) committed; Phase 10a (evaluation tooling) implemented, awaiting owner review. No real-music results yet (Phase 10b).** The code so far: the package skeleton, configuration, data types, exceptions, logging, `load_audio` (WAV, FLAC, OGG, MP3 with validation and clear errors), `preprocess_audio` (mono, resampling to 11 025 Hz, peak normalisation), `compute_spectrogram` (block-wise STFT in dB relative to the maximum), `detect_peaks` (local maxima with a floor, a band, and a per-second cap), `FingerprintGenerator` (landmark pairs packed into 25-bit hashes, with a pickle-free serialised form), posting-list statistics, `FingerprintRepository` (an SQLite library of songs and fingerprints with a covering hash index, atomic registration, migrations, and an integrity check), `SongMatcher` (hash lookup, time-offset voting, ranking, and the match/no-match rule), `Recognizer` (register and identify from one object, with per-stage timings), the `sonic-fingerprint` command line (`register`, `identify`, `list`, `remove`, `stats`, `verify`), test-condition tools (noise, gain, crop, band-pass, MP3 re-encoding, reverb, speed change), the evaluation harness (`python -m sonic_fingerprint.evaluation`: dataset manifest checks, a seeded split and excerpts, accuracy metrics with 95 % Wilson intervals, latency, indexed-versus-linear lookup, and the EV/EXP scenarios), a deterministic synthetic-song generator for tests, and waveform/spectrogram/peak/landmark plots. Everything below marked *(planned)* describes the design in [`docs/`](docs/) and is not implemented yet. See the [roadmap](#roadmap) and [`docs/09_DEVELOPMENT_ROADMAP.md`](docs/09_DEVELOPMENT_ROADMAP.md) for real status.

This is an independent educational and portfolio project. It is not affiliated with Shazam, Apple, or any commercial service.

## What it will do *(planned)*

Given a short — possibly noisy — recording, identify which song in a reference library it came from and report how strong the evidence is, **without comparing the recording against whole audio files**. Instead it compares compact fingerprints:

1. Decode and validate the audio.
2. Convert to mono, a fixed sample rate, and a normalised level.
3. Compute a spectrogram (short-time Fourier transform).
4. Keep only the strongest local spectral peaks — a sparse "constellation".
5. Pair nearby peaks into *landmarks* and encode each pair as a compact integer hash.
6. Look the hashes up in an indexed SQLite table.
7. For each candidate song, count how many matches agree on one consistent time offset.
8. Return the song (or "not recognised") with the evidence behind the decision.

## How it works

```
 audio ─► mono, 11 025 Hz, normalised ─► spectrogram ─► peaks ─► landmark hashes ─┐
                                                                                   ▼
                                           query hashes ──► index lookup ──► offset voting ──► result
                                   (reference songs are fingerprinted the same way and stored in SQLite)
```

- **Fingerprint.** A hash packs (anchor frequency bin, target frequency bin, time difference) into 25 bits. It is stable under noise and level changes because it depends on *relative* spectral landmarks, not on absolute amplitude.
- **Matching.** If a clip is an excerpt of a song, every shared landmark implies the same `reference time − query time`. True matches pile up on one offset; coincidences do not.
- **Honest scores.** The result carries a status (`STRONG_MATCH`, `WEAK_MATCH`, `NO_MATCH`) and a heuristic confidence score. The score is **not** a probability.

Details: [`docs/05_FINGERPRINT_ALGORITHM.md`](docs/05_FINGERPRINT_ALGORITHM.md).

## Architecture

A layered Python library with two thin clients (a CLI and a Streamlit dashboard) on top of one UI-independent facade.

```
 CLI / Streamlit dashboard
          │
      Recognizer (engine)
   ┌──────┼───────────────┐
 audio   fingerprint     matching ──► SQLite repository (hash index)
 (load,  (STFT, peaks,   (offset voting,
 resample) hashing)       decision)
```

Details: [`docs/02_SYSTEM_ARCHITECTURE.md`](docs/02_SYSTEM_ARCHITECTURE.md).

## Technology stack

Python 3.11+ · NumPy · SciPy · SoundFile · SQLite · Matplotlib (optional) · Streamlit (optional) · pytest · ruff · mypy.
Rationale and version policy: [`docs/03_TECHNICAL_SPECIFICATION.md`](docs/03_TECHNICAL_SPECIFICATION.md).

## Installation *(planned — not yet available)*

```bash
python3.12 -m venv ~/.venvs/sonic-fingerprint
source ~/.venvs/sonic-fingerprint/bin/activate
pip install ".[ui]"
```

## Usage *(command line and Python API implemented in Phase 08; the dashboard is planned for Phase 11 — see [`docs/07_API_AND_MODULE_CONTRACTS.md`](docs/07_API_AND_MODULE_CONTRACTS.md) §9–§10)*

```bash
sonic-fingerprint register song.wav --title "Title" --artist "Artist"
sonic-fingerprint identify clip.wav
sonic-fingerprint list
sonic-fingerprint stats
sonic-fingerprint verify
streamlit run app/streamlit_app.py   # planned (Phase 11)
```

```python
from sonic_fingerprint import Recognizer
with Recognizer.open(db_path="library.sqlite3") as rec:
    result = rec.identify("clip.wav")
    print(result.status, result.best)
```

## Evaluation results

*None yet.* A synthetic robustness check (scenario `SYN-ROBUST`, `experiments/robustness_report.py`) exercises noise, gain, length, band-limit and MP3 conditions on generated test signals; it is not music and its numbers are not accuracy results. The evaluation harness exists (Phase 10a) but has only been run on generated songs to test it; the real-music runs on Creative-Commons tracks from Jamendo come in Phase 10b. Results will be published in `docs/evaluation-results.md`, generated from committed result files, using only audio that is owned, public-domain, or licensed for this use. Every accuracy or latency number in this README will cite a result file. See [`docs/08_TESTING_AND_EVALUATION.md`](docs/08_TESTING_AND_EVALUATION.md) for the protocol.

## Limitations *(by design; to be confirmed by measurement)*

- Not invariant to tempo or pitch changes.
- Very short clips (< 2 s) and heavy noise reduce reliability.
- Recognises only songs registered in the local library; it has no online catalogue.
- Near-duplicate versions of one song in the same library can produce ambiguous results.
- Confidence scores are heuristic, not calibrated probabilities.

A fuller list is in [`docs/05_FINGERPRINT_ALGORITHM.md`](docs/05_FINGERPRINT_ALGORITHM.md) §14.

## Roadmap

| Phase | Title | Status |
|---|---|---|
| 00 | Specification & freeze | Drafted; awaiting owner review |
| 01 | Project foundation & architecture | Committed and pushed (in `main`) |
| 02 | Audio ingestion & validation | Committed and pushed (in `main`) |
| 03 | Audio preprocessing | Committed and pushed (in `main`) |
| 04 | FFT & spectrogram | Committed and pushed (in `main`) |
| 05 | Peak detection | Committed and pushed (in `main`) |
| 06 | Fingerprint generation & hashing | Committed and pushed (in `main`) |
| 07 | Fingerprint database & indexing | Committed and pushed (in `main`) |
| 08 | Song matching engine (+ CLI) | Committed and pushed (in `main`) |
| 09 | Confidence scoring & robustness | Committed and pushed |
| 10a | Evaluation tooling | Implemented and tested; awaiting owner review |
| 10b | Real-music evaluation & benchmarking (Jamendo) | Planned |
| 11 | Application interface | Planned |
| 12 | Testing, optimisation & reliability | Planned |
| 13 | Documentation, release & publication | Planned |

## Documentation

| Document | Contents |
|---|---|
| [`CLAUDE.md`](CLAUDE.md) | Persistent instructions for the AI coding agent |
| [`docs/01_PROJECT_REQUIREMENTS.md`](docs/01_PROJECT_REQUIREMENTS.md) | Vision, requirements, scope, acceptance criteria, glossary |
| [`docs/02_SYSTEM_ARCHITECTURE.md`](docs/02_SYSTEM_ARCHITECTURE.md) | Modules, dependency rules, data flow |
| [`docs/03_TECHNICAL_SPECIFICATION.md`](docs/03_TECHNICAL_SPECIFICATION.md) | Stack, packaging, configuration, logging, environment |
| [`docs/04_AUDIO_PROCESSING_SPEC.md`](docs/04_AUDIO_PROCESSING_SPEC.md) | Loading, validation, preprocessing |
| [`docs/05_FINGERPRINT_ALGORITHM.md`](docs/05_FINGERPRINT_ALGORITHM.md) | STFT, peaks, landmarks, hashing, matching, parameters, experiments |
| [`docs/06_DATABASE_DESIGN.md`](docs/06_DATABASE_DESIGN.md) | Schema, indexes, transactions, migrations |
| [`docs/07_API_AND_MODULE_CONTRACTS.md`](docs/07_API_AND_MODULE_CONTRACTS.md) | Types, signatures, exceptions, CLI |
| [`docs/08_TESTING_AND_EVALUATION.md`](docs/08_TESTING_AND_EVALUATION.md) | Test catalogue, metrics, evaluation protocol |
| [`docs/09_DEVELOPMENT_ROADMAP.md`](docs/09_DEVELOPMENT_ROADMAP.md) | 13 phases, freeze gate, traceability |
| [`docs/10_CODING_STANDARDS.md`](docs/10_CODING_STANDARDS.md) | Code, test, and git rules |
| [`docs/11_ARCHITECTURE_DECISIONS.md`](docs/11_ARCHITECTURE_DECISIONS.md) | ADRs and open decisions |

## Legal note on audio

Use Sonic Fingerprint only with audio you own or have the right to use. This repository does not contain, and will not contain, copyrighted recordings; evaluation datasets are described by manifests listing each track's licence.

## License

MIT — see [`LICENSE`](LICENSE).

## Reference

A. Wang, "An Industrial-Strength Audio Search Algorithm," *Proc. ISMIR*, 2003.
