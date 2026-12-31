# 10 — Coding Standards

| | |
|---|---|
| **Document ID** | SF-10 |
| **Version** | 0.1.0-draft |
| **Status** | Draft — pending Specification Freeze |
| **Last updated** | 2027-01-01 |
| **Depends on** | [02](02_SYSTEM_ARCHITECTURE.md), [03](03_TECHNICAL_SPECIFICATION.md), [07](07_API_AND_MODULE_CONTRACTS.md) |
| **Applies to** | All code in `src/`, `app/`, `tests/`, `experiments/` |

These rules are requirements, not suggestions. A review that finds a violation sends the change back.

---

## 1. Principles

1. **Clarity over cleverness.** The reader should be able to match code to the spec line by line.
2. **The spec is the source of truth.** Names, shapes, dtypes, and error types come from [05](05_FINGERPRINT_ALGORITHM.md) and [07](07_API_AND_MODULE_CONTRACTS.md). Do not rename or reinterpret them.
3. **Small, honest changes.** One logical change at a time; no drive-by refactors; no speculative features.
4. **No unnecessary abstractions.** Add a class, base class, plugin mechanism, or factory only when a *current* requirement needs it. Three similar lines beat a premature abstraction. The only sanctioned abstractions are those in [07](07_API_AND_MODULE_CONTRACTS.md) (`HashIndex`, `SongCatalog`, the facade).
5. **Fail loudly and specifically.** Never swallow errors; never return a plausible-looking wrong answer.

## 2. Language and typing

- Python ≥ 3.11. Every module starts with `from __future__ import annotations`.
- **Full type hints** on every function, method, and module-level variable of non-obvious type. `mypy --strict` must pass on `src/`. `Any` requires an inline comment explaining why; `# type: ignore[code]` requires the code and a reason.
- NumPy types: `npt.NDArray[np.float32]`, never bare `np.ndarray`. **Shape, dtype, and units are part of the contract** and appear in docstrings.
- **Immutability:** data types are `@dataclass(frozen=True, slots=True)`; config classes likewise. Arrays stored in frozen dataclasses are made read-only (`arr.flags.writeable = False`). Functions never mutate their arguments.
- Prefer `pathlib.Path` over string paths; accept `str | os.PathLike[str]` at public boundaries.
- Prefer `enum.Enum` for closed sets; `Literal[...]` for small option strings in signatures.
- No mutable default arguments. No wildcard imports. No `global`.
- Do not use `assert` for input validation (it disappears under `-O`); raise the specified exception. `assert` is permitted for internal invariants that indicate a bug.

## 3. Style and linting

- **PEP 8**, enforced by `ruff format` (line length 100) and `ruff check`.
- Ruff rule selection (`pyproject.toml`): `E, F, W, I, N, UP, B, C4, SIM, RUF, NPY, PTH, T20, PLR2004, D`.
  - `T20` flags `print`; `PLR2004` flags magic values in comparisons; `D` enforces docstrings with `convention = "google"`.
  - Per-file ignores: `tests/**` ignore `D` and `PLR2004`; `src/sonic_fingerprint/main.py` and `src/sonic_fingerprint/evaluation/__main__.py` (the evaluation command line, Phase 10) ignore `T20`; `experiments/**` ignores `T20` (demo and experiment scripts report to stdout; they are not part of the package, and T-ARCH-04 still forbids `print` in `src/`).
  - Third-party packages without type information (currently `soundfile` and `scipy`) get a `[[tool.mypy.overrides]]` entry with `ignore_missing_imports = true`; code that uses them annotates the returned values explicitly so `Any` does not spread.
- Naming: `snake_case` functions/variables, `PascalCase` classes, `UPPER_SNAKE_CASE` module constants, leading underscore for private names. Names carry units where ambiguity exists: `duration_s`, `sample_rate`, `freq_hz`, `hop_length` (samples), `offset_frames`.
- Imports: standard library, third party, first party (ruff `I` sorts them). Absolute imports within the package.
- Function length: if a function needs scrolling, split it — unless the spec's algorithm is one linear procedure (then keep it together and comment the steps with the spec section).
- Comments explain **why** and cite spec sections (`# 05 §5.3: cap per 1-second block`). Do not narrate what the code obviously does. No commented-out code. No unlabeled `TODO` (use `TODO(phase-NN): …` and track it).

## 4. Constants and configuration — no magic numbers

- A numeric literal that is a *tunable parameter* lives in a config dataclass ([03](03_TECHNICAL_SPECIFICATION.md) §7) with a docstring citing its register entry (`P-xx`).
- A numeric literal that is a *mathematical or format constant* becomes a named module constant with a comment (`DB_PER_DECADE_AMPLITUDE = 20.0  # 20·log10 for amplitude ratios`; `FRAMES_PER_BLOCK = 2048  # 05 §3.4, memory bound only`).
- Allowed bare literals: `0`, `1`, `2`, `-1`, `0.5`, array-index arithmetic, and sizes derived from named values.
- Defaults are defined **once**. Tests read defaults from the config class; they do not repeat the numbers (except where a test deliberately pins a value, with a comment).

## 5. Module design and separation of concerns

- Obey the dependency rules in [02](02_SYSTEM_ARCHITECTURE.md) §2.1. A new import across layers needs a design discussion, not a quick edit.
- **Pure functions for DSP** (`signal_processing`, `fingerprint.hashing`, `matching` internals): no I/O, no globals, no hidden state, no logging side effects beyond `DEBUG`.
- I/O lives in `audio.loader`, `database.repository`, `main`, `app`, and `evaluation`.
- No logic in `__init__.py` beyond re-exports.
- A module does one thing; if a file exceeds ~400 lines, check whether it has two jobs.
- No circular imports; no function-level imports to dodge a cycle (fix the layering). The sole sanctioned lazy import is `matplotlib` in `visualization.plots`.

## 6. Errors and exceptions

- Raise the exception specified in [07](07_API_AND_MODULE_CONTRACTS.md) §2. Do not invent new ones without updating that document.
- Catch narrowly (`except soundfile.LibsndfileError`, `except sqlite3.IntegrityError`) and **translate at the module boundary**: `raise AudioTooShortError(...) from exc`.
- No bare `except:` and no `except Exception:` that swallows; the only permitted broad catch is at the very top of the CLI/dashboard to render an unexpected error once, and it re-raises with `--log-level DEBUG`.
- Error messages state *what* failed, *which input* (file name, not full path), and *what to do*, using the templates in [04](04_AUDIO_PROCESSING_SPEC.md) §9.
- Clean up with context managers (`with`), not manual `try/finally`, where possible. Database transactions follow [06](06_DATABASE_DESIGN.md) §6 exactly.

## 7. Logging

- `log = logging.getLogger(__name__)` per module; lazy formatting (`log.info("registered %s", name)`), never f-strings in log calls.
- The library never configures logging and never calls `print` (`T-ARCH-04`). Only `main.py`, `evaluation/__main__.py` and `app/` may configure logging; only the two command lines, `main.py` and `evaluation/__main__.py`, print results.
- Levels and content rules: [03](03_TECHNICAL_SPECIFICATION.md) §8. Never log audio samples or full hash arrays at INFO or above.

## 8. Performance and numerical code

- **Correctness first; measure before optimising.** An optimisation PR must include a profile showing the bottleneck and before/after timings. No unmeasured "speed-ups".
- Vectorise with NumPy over samples, frames, bins, and landmarks. Python-level loops are allowed where the spec's algorithm is per-second-block or per-anchor ([05](05_FINGERPRINT_ALGORITHM.md) §5.5, §6.2) until profiling shows they matter.
- Dtypes are explicit: create arrays with `dtype=`; store audio and spectrograms as `float32`; compute in `float64` where precision matters; hashes `uint32`; frames `int32`; database interchange `int64`. Beware silent upcasts and integer overflow in packing (`np.uint32` shifts — cast before shifting).
- Never compare floats with `==` in logic or tests; use `np.isclose`/`np.testing.assert_allclose` with an explicit tolerance and a comment saying why that tolerance.
- Avoid copies of large arrays; free (`del`) large intermediates in the long pipeline ([04](04_AUDIO_PROCESSING_SPEC.md) §11); never hold all windowed frames in memory ([05](05_FINGERPRINT_ALGORITHM.md) §3.4).
- **Determinism** ([05](05_FINGERPRINT_ALGORITHM.md) §5.4): explicit sort keys; stable sorts; no iteration over `set`/`dict` to produce ordered output; randomness only via `numpy.random.default_rng(seed)` passed in as an argument. No `np.random.seed`, no global RNG, no time- or environment-dependent behaviour in the engine.
- No global `np.seterr`; use `np.errstate` locally and only with a reason.

## 9. Testing standards

- Every new function/branch has a test; every bug fix starts with a failing test. Test IDs follow [08](08_TESTING_AND_EVALUATION.md) §9 and appear in the test name or docstring (`def test_t_stft_03_sine_peaks_at_expected_bin`).
- Arrange–Act–Assert; one behaviour per test; descriptive names `test_<unit>_<behaviour>`.
- Tests are deterministic and independent: no order dependence, no shared mutable state, no network, no reliance on the working directory (`tmp_path`, fixtures).
- Do **not** weaken, skip, or delete a failing test to make a phase pass. Skips need a stated reason and are limited to unavailable optional capabilities.
- Test the contract (inputs, outputs, exceptions), not private implementation details.
- Coverage thresholds: NFR-07. Property/invariant tests for gain invariance, determinism, and shift equivariance are mandatory.
- Never claim a test passes without running it; show the output.

## 10. Dependencies

- The core install is NumPy + SciPy + SoundFile ([03](03_TECHNICAL_SPECIFICATION.md) §1). **Adding any dependency requires an ADR.** Prefer the standard library.
- Pin by range in `pyproject.toml`; record exact versions in result files and the release lock file.
- No dependency may be imported at module level if it is optional (`matplotlib`, `streamlit`).
- No network access, no telemetry, no downloads at import or runtime.

## 11. Git conventions

- Branch per phase: `phase-NN-<slug>`. `main` stays green and releasable.
- Commit message: `phase-NN: <imperative summary, ≤ 72 chars>`, blank line, then *why* (and what changed in behaviour) where not obvious. One logical change per commit. No `Co-Authored-By` trailer (owner preference).
- **Five commits per phase**, ordered by dependency (tooling and config, core code, tests and CLI, docs and status board) so that each commit passes the tests on its own. The implementer verifies this by applying the commits in order to a scratch copy and running the tests at each step. A phase that cannot split coherently into five gets the closest honest split and an explanation, never padding.
- Never commit: audio, databases (`*.sqlite3`), virtual environments, caches, large result artefacts, secrets. Manifests and small result JSON are committed.
- **Do not commit or push without reviewing the changed files and receiving the owner's approval.** Never force-push `main`. Never rewrite published history.
- Releases: annotated tag `vMAJOR.MINOR.PATCH`; `CHANGELOG.md` updated in the release commit.

## 12. Documentation in code

- Public functions/classes have Google-style docstrings: one-line summary, `Args` (with shape/dtype/units for arrays), `Returns`, `Raises`. Reference the governing spec section.
- Private helpers need a docstring only when their purpose is not obvious from the name.
- When behaviour deviates from a spec, fix the spec first ([09](09_DEVELOPMENT_ROADMAP.md) §1.3).

## 13. Review checklist (used by implementer before asking for review, and by reviewer)

- [ ] Matches the signatures, shapes, dtypes, and exceptions in [07](07_API_AND_MODULE_CONTRACTS.md)?
- [ ] Algorithm matches [05](05_FINGERPRINT_ALGORITHM.md) (including tie-breaking and ordering)?
- [ ] No unexplained literals; every parameter in config with its `P-xx` cited?
- [ ] Layering rules of [02](02_SYSTEM_ARCHITECTURE.md) §2.1 respected; no new dependency?
- [ ] Tests for new behaviour, the error paths, and the invariants (determinism, gain invariance)?
- [ ] Required test IDs for the phase all pass; `ruff`, `mypy` clean; no regressions?
- [ ] No `print`, no swallowed exceptions, no global state, no mutation of inputs?
- [ ] Docs/specs/ADR updated for any deviation; status board updated with evidence?
- [ ] Diff contains nothing unrelated to the phase?
