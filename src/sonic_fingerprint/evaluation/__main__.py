"""Evaluation command line: ``python -m sonic_fingerprint.evaluation`` (docs/08 section 8).

Commands:

* ``run``: verify the dataset files, run one scenario on one pool, and write a result file
  ``<scenario>_<pool>_<UTC>_<gitsha>.json`` to ``--out``.
* ``verify``: check every manifest file's SHA-256 and stop there.
* ``scenarios``: list the scenario ids.

The test pool is evaluated once per frozen configuration (docs/05 section 13.2): ``run``
refuses ``--pool test`` when ``--out`` already holds a test result for the same scenario
and configuration. Besides ffmpeg (``evaluation.augment``), this is the only module that
runs a program: ``git``, with an argument list, to record the commit and whether the
working tree had uncommitted changes (docs/03 section 11). Like ``main.py`` it prints its
results; errors go to stderr as one line.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sonic_fingerprint.config import load_config
from sonic_fingerprint.errors import ConfigurationError
from sonic_fingerprint.logging_utils import setup_logging

log = logging.getLogger(__name__)

PROGRAM_NAME = "python -m sonic_fingerprint.evaluation"

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_USAGE = 2  # argparse's own code
EXIT_DATASET = 3
EXIT_REFUSED = 4
EXIT_CONFIG = 5

GIT_TIMEOUT_S = 10.0
UNKNOWN_SHA = "unknown"

MSG_TEST_DONE = (
    "the test pool was already evaluated for {scenario} with this configuration ({file}); "
    "docs/05 section 13.2 allows one test run per frozen configuration"
)
MSG_BAD_SIZES = "--sizes must be comma-separated positive integers, got {value!r}"


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _sizes(text: str) -> tuple[int, ...]:
    try:
        sizes = tuple(int(part) for part in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(MSG_BAD_SIZES.format(value=text)) from None
    if not sizes or min(sizes) < 1:
        raise argparse.ArgumentTypeError(MSG_BAD_SIZES.format(value=text))
    return sizes


def build_parser() -> argparse.ArgumentParser:
    """The argument parser (exposed for tests)."""
    parser = argparse.ArgumentParser(prog=PROGRAM_NAME, description=__doc__.splitlines()[0])
    parser.add_argument("--log-level", default=None, help="DEBUG, INFO, WARNING (default)")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run one scenario and write a result file")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--data-dir", required=True, type=Path)
    run.add_argument("--scenario", required=True)
    run.add_argument("--pool", required=True, choices=("dev", "test"))
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--config", type=Path, default=None, help="TOML configuration file")
    run.add_argument("--seed", type=int, default=None, help="query seed (default 42)")
    run.add_argument("--per-length", type=_positive, default=None, help="excerpts per length")
    run.add_argument("--library-size", type=_positive, default=None)
    run.add_argument("--max-unknown", type=_positive, default=None)
    run.add_argument("--sizes", type=_sizes, default=None, help="scale scenarios, e.g. 10,100")
    run.add_argument("--keep-libraries", action="store_true")

    verify = commands.add_parser("verify", help="check the dataset files' SHA-256")
    verify.add_argument("--manifest", required=True, type=Path)
    verify.add_argument("--data-dir", required=True, type=Path)

    commands.add_parser("scenarios", help="list scenario ids")
    return parser


def git_state(folder: Path) -> tuple[str, bool | None]:
    """Short commit SHA and whether the working tree has uncommitted changes.

    Returns ``("unknown", None)`` when ``git`` or the repository is unavailable.
    """
    program = shutil.which("git")
    if program is None:
        return UNKNOWN_SHA, None

    def git(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(  # fixed argument list, no shell
            [program, *arguments],
            cwd=folder,
            capture_output=True,
            text=True,
            check=False,
            timeout=GIT_TIMEOUT_S,
        )

    head = git("rev-parse", "--short", "HEAD")
    if head.returncode != 0:
        return UNKNOWN_SHA, None
    status = git("status", "--porcelain")
    return head.stdout.strip(), bool(status.stdout.strip()) if status.returncode == 0 else None


def _previous_test_result(
    out: Path, scenario: str, fingerprint_id: str, matching: Any
) -> Path | None:
    """A test-pool result for the same scenario and configuration, if ``out`` has one."""
    for path in sorted(out.glob(f"{scenario}_test_*.json")):
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            previous.get("pool") == "test"
            and previous.get("fingerprint_config_id") == fingerprint_id
            and previous.get("matching_config") == matching
        ):
            return path
    return None


def _run(args: argparse.Namespace) -> int:
    from sonic_fingerprint.evaluation import benchmark, dataset, scenarios

    scenario = scenarios.get_scenario(args.scenario)
    config = load_config(args.config, env={})
    tracks = dataset.load_manifest(args.manifest)
    in_pool = [t for t in tracks if t.pool == args.pool]
    dataset.verify_files(in_pool, args.data_dir)
    if args.pool == "test":
        previous = _previous_test_result(
            args.out, scenario.id, config.fingerprint.config_id, dataclasses.asdict(config.matching)
        )
        if previous is not None:
            print(
                f"error: {MSG_TEST_DONE.format(scenario=scenario.id, file=previous.name)}",
                file=sys.stderr,
            )
            return EXIT_REFUSED
    options: dict[str, Any] = {
        "library_size": args.library_size,
        "max_unknown": args.max_unknown,
        "keep_libraries": args.keep_libraries,
    }
    if args.seed is not None:
        options["seed"] = args.seed
    if args.per_length is not None:
        options["per_length"] = args.per_length
    if args.sizes is not None:
        options["sizes"] = args.sizes
    result = scenarios.run_scenario(
        scenario, tracks, args.data_dir, args.pool, config, progress=_progress, **options
    )
    sha, dirty = git_state(Path.cwd())
    created = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    result = {
        **result,
        "git_sha": sha,
        "dirty": dirty,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": benchmark.environment(),
    }
    result["dataset"] = {**result["dataset"], "manifest_sha256": dataset.file_sha256(args.manifest)}
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{scenario.id}_{args.pool}_{created}_{sha}.json"
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(path)
    return EXIT_OK


def _progress(message: str) -> None:
    """Progress goes to stderr; stdout carries only the result path."""
    print(message, file=sys.stderr)


def _verify(args: argparse.Namespace) -> int:
    from sonic_fingerprint.evaluation import dataset

    tracks = dataset.load_manifest(args.manifest)
    dataset.verify_files(tracks, args.data_dir)
    print(f"{len(tracks)} files match the manifest")
    return EXIT_OK


def _list() -> int:
    from sonic_fingerprint.evaluation.scenarios import SCENARIOS

    for scenario in SCENARIOS.values():
        print(f"{scenario.id}\t{scenario.title}")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation command line; return the exit code."""
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "verify":
            return _verify(args)
        return _list()
    except ConfigurationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_DATASET
    except Exception as exc:  # the command line reports, never shows a traceback
        log.debug("unexpected error", exc_info=True)
        print(f"error: unexpected {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_UNEXPECTED


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
