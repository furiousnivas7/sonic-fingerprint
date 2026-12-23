"""Command-line entry point.

Phase 01 provides only ``--version`` and ``--help``. The ``register``, ``identify``,
``list``, ``remove``, ``stats`` and ``verify`` commands and the global ``--db``,
``--config`` and ``--log-level`` options are specified in docs/07 section 10 and arrive in
Phase 08. This is the only module allowed to print (docs/10 section 7).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from sonic_fingerprint import __version__

PROGRAM_NAME = "sonic-fingerprint"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser for the command-line interface.
    """
    parser = argparse.ArgumentParser(
        prog=PROGRAM_NAME,
        description="Audio identification engine using landmark-based fingerprinting.",
    )
    parser.add_argument("--version", action="version", version=f"{PROGRAM_NAME} {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments without the program name; ``sys.argv[1:]`` when ``None``.

    Returns:
        The process exit code (docs/07 section 10).
    """
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
