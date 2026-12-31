# Sonic Fingerprint — Claude Instructions

## Project objective

Build an audio identification engine using traditional digital signal processing and landmark-based audio fingerprinting (a simplified, transparent re-implementation of Wang, ISMIR 2003). Implement the algorithm ourselves; do not use a fingerprinting library.

## Where things stand

Specification pack in `docs/` (status: **Draft — pending Specification Freeze**). **Phases 01–08 are merged into `main`. Phase 09 is committed and pushed on `phase-09-robustness`, not yet merged. Phase 10 is split into 10a and 10b ([docs/09](docs/09_DEVELOPMENT_ROADMAP.md)). Phase 10a (evaluation tooling: `dataset.py`, accuracy metrics, `benchmark.py`, `scenarios.py`, `python -m sonic_fingerprint.evaluation`, `reverb`, `speed_change`, `experiments/fetch_jamendo.py`) is implemented and tested on `phase-10-evaluation-tooling`, awaiting owner review.** Phase 10b (real music from Jamendo, OD-07) needs the owner's `JAMENDO_CLIENT_ID`; never write that id to a file or log. Do not start Phase 10b until the owner has approved Phase 10a and your Phase 10b plan ([docs/09](docs/09_DEVELOPMENT_ROADMAP.md) §1).

## Documentation first

Before implementing any feature, read the relevant documents in `docs/`. Precedence when documents disagree (highest first):

1. `docs/01_PROJECT_REQUIREMENTS.md`
2. Accepted ADRs in `docs/11_ARCHITECTURE_DECISIONS.md`
3. `docs/07_API_AND_MODULE_CONTRACTS.md`
4. `docs/05_FINGERPRINT_ALGORITHM.md`, `docs/06_DATABASE_DESIGN.md`, `docs/04_AUDIO_PROCESSING_SPEC.md`
5. `docs/02_SYSTEM_ARCHITECTURE.md`, `docs/03_TECHNICAL_SPECIFICATION.md`
6. `docs/08_TESTING_AND_EVALUATION.md`, `docs/09_DEVELOPMENT_ROADMAP.md`, `docs/10_CODING_STANDARDS.md`
7. `README.md`

**Never resolve a conflict silently.** Stop, report the conflict, and propose which document to fix.

## Environment (read before running anything)

- The default `python3` here is **3.10 — do not use it.** Use `/opt/homebrew/bin/python3.12`.
- Create the virtual environment **outside** the repo: `~/.venvs/sonic-fingerprint`. Put databases, datasets, and result directories **outside** iCloud-managed folders. The repository lives at **`~/dev/sonic-fingerprint`** (moved out of iCloud-synced `~/Documents` on 2026-12-24, OD-09); a copy left under `~/Documents/GitHub/` is stale — never work there.
- **Disk space is critically low on this machine.** Run `df -h .` before installing or generating data; if free space is under 3 GB, stop and tell the owner. Never delete files you did not create to make room.
- If a file read hangs or times out and `ls -lO` shows `dataless`, iCloud has evicted it. Do not retry in a loop: report it.
- Lowest-version check (OD-08): use a throw-away **Python 3.11** env in the scratchpad (never in the repo) with every dependency pinned to its lower bound in `pyproject.toml`; on 3.12 the oldest scipy is not installable. Delete it afterwards.
- Never run a formatter over `docs/` or `*.md`: ruff ≥ 0.17 reformats code blocks in Markdown (`pyproject.toml` excludes `*.md`). When you mutate source to test a test, clear `__pycache__` afterwards (same-second edits leave stale bytecode).
- Details: [docs/03](docs/03_TECHNICAL_SPECIFICATION.md) §6.

## Commands (after Phase 01)

```bash
source ~/.venvs/sonic-fingerprint/bin/activate
pytest -m "not slow and not realdata and not ffmpeg"     # fast tests
pytest                                                   # all tests
ruff check . && ruff format --check . && mypy src        # lint, format, types
pytest --cov=sonic_fingerprint --cov-report=term-missing
sonic-fingerprint --help
streamlit run app/streamlit_app.py
```

## Architecture rules

- Follow the approved architecture ([docs/02](docs/02_SYSTEM_ARCHITECTURE.md)). The recognition engine must work without Streamlit; the package never imports `streamlit`, and imports `matplotlib` only lazily.
- Obey the dependency directions in docs/02 §2.1. `signal_processing`, `fingerprint`, and `matching` do no I/O. Only `database.repository` contains SQL.
- Do not introduce new architectural patterns, modules, or dependencies without documenting the decision (ADR) and getting approval.

## Contracts

- `docs/07` is the interface of record: signatures, shapes, dtypes, ordering guarantees, exceptions. **Do not silently change a module contract.** If one must change: stop, propose it, update docs/07 and affected specs in the same change, add a change-log line, then implement ([docs/07](docs/07_API_AND_MODULE_CONTRACTS.md) §12).
- Time is an integer **frame index** everywhere stored or matched.

## Algorithm parameters

- Values in `docs/05` §12 are **candidates**. Do not tune by feel. Change a default only by running its experiment (EXP-xx), recording a result file, and updating the ADR.
- Never invent a parameter without a register entry and a rationale. No unexplained literals: tunables go in `config.py`; constants get a named constant with a spec citation ([docs/10](docs/10_CODING_STANDARDS.md) §4).
- The confidence score is **not a probability**. Never call it one.

## Implementation rules

- Implement **one phase at a time**, on branch `phase-NN-<slug>`.
- Per phase: read the spec → post a short plan (files, tests, specs, risks) → **wait for approval** → implement in small reviewable changes → verify → report → await approval to commit.
- Full type hints (`mypy --strict`), `ruff`-clean, Google-style docstrings with array shapes/dtypes/units. Frozen dataclasses; never mutate inputs.
- Write tests for all new functionality, using the test IDs in [docs/08](docs/08_TESTING_AND_EVALUATION.md) §9. Unit-test audio is generated in code — never commit audio files.
- Avoid unnecessary dependencies and unnecessary abstractions. Determinism rules: [docs/05](docs/05_FINGERPRINT_ALGORITHM.md) §5.4.
- Use `logging`, never `print` (except CLI result output in `main.py`).
- Profile before optimising; include before/after numbers.

## Verification

- **Never claim implementation is complete without running the relevant tests.** Show the real output, including failures.
- Never weaken, skip, or delete a failing test to make a phase pass. Skips are only for genuinely unavailable optional capabilities, with a reason.
- Distinguish in every report: *implemented* · *tested and verified* · *committed and pushed* · *released*. A phase is done only when "tested and verified" has evidence the owner has seen.
- Report results honestly: accuracy/latency claims must cite a result file; failed acceptance criteria are reported as failures.

## Git

- **Do not commit or push without reviewing the changed files and receiving approval.** Never force-push `main`; never rewrite published history.
- Commit messages: `phase-NN: <imperative summary>`; one logical change per commit. **No `Co-Authored-By` trailer** (owner preference).
- **Five commits per phase.** Once a phase is verified, hand the owner exactly five commits: for each, the message, the files it contains, and the `git add` / `git commit` commands. Order them by dependency (tooling and config, then core code, then tests and CLI, then docs and status board) so each commit passes the tests on its own, and **prove that** before claiming it: apply the commits one by one to a scratch copy outside the repo and run the tests at each step. If a phase truly cannot split into five coherent commits, say why and propose the closest split; never pad. The owner runs the commands unless they ask you to.
- Never commit audio, `*.sqlite3`, virtual environments, caches, or secrets. Commit manifests and small result JSON only.

## Phase completion criteria

A phase is complete when: its required tests pass; `ruff`/`mypy` are clean; acceptance criteria in [docs/09](docs/09_DEVELOPMENT_ROADMAP.md) §5 are demonstrated with output; any spec deviation is documented; the status board is updated with evidence; and the owner approves.

## Things never to do

- Start a phase without an approved plan.
- Use evaluation **test-split** data for tuning, or evaluate the test split more than once per frozen configuration ([docs/05](docs/05_FINGERPRINT_ALGORITHM.md) §13.2).
- Add audio you do not have the licence for to any dataset ([docs/01](docs/01_PROJECT_REQUIREMENTS.md) NFR-09).
- Present synthetic-audio results as evidence about real music.
- Silently work around a spec problem — report it.
