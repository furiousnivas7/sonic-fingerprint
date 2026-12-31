"""Command-line entry point (docs/07 section 10).

Commands: ``register``, ``identify``, ``list``, ``remove``, ``stats`` and ``verify``, with
the global options ``--db``, ``--config``, ``--log-level`` and ``--version``. Results go
to stdout; errors go to stderr as one line, ``error: <message>``, with a traceback only at
``--log-level DEBUG``. This is the only module allowed to print (docs/10 section 7).

The engine (and with it SciPy) is imported only when a command runs, so ``--help`` and
``--version`` stay fast.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from collections.abc import Callable, Sequence
from enum import Enum
from typing import TYPE_CHECKING, Any

from sonic_fingerprint import __version__
from sonic_fingerprint.config import EngineConfig, load_config
from sonic_fingerprint.errors import (
    AudioError,
    ConfigurationError,
    DatabaseError,
    DuplicateSongError,
    FingerprintError,
    ProcessingError,
    SongNotFoundError,
)
from sonic_fingerprint.logging_utils import setup_logging
from sonic_fingerprint.models import RecognitionResult, Song

if TYPE_CHECKING:
    from sonic_fingerprint.engine import Recognizer

log = logging.getLogger(__name__)

PROGRAM_NAME = "sonic-fingerprint"

# Exit codes (docs/07 section 10).
EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_USAGE = 2  # argparse's own code
EXIT_AUDIO = 3
EXIT_DUPLICATE = 4
EXIT_DATABASE = 5
EXIT_NOT_FOUND = 6
EXIT_VERIFY_FAILED = 7

_MS_PER_S = 1000.0
CONFIDENCE_NOTE = "not a probability"  # docs/05 section 10.3
MSG_BLANK_TITLE = "--title must not be blank"
MSG_BAD_TOP = "--top must be at least 1"
MSG_UNEXPECTED = "unexpected {kind}: {message}"


# ------------------------------------------------------------------------ parser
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
    parser.add_argument("--db", metavar="PATH", help="library file (default: library.db_path)")
    parser.add_argument("--config", metavar="PATH", help="TOML configuration file")
    parser.add_argument(
        "--log-level",
        metavar="LEVEL",
        help="DEBUG, INFO, WARNING (default) or ERROR; DEBUG also shows tracebacks",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    register = commands.add_parser("register", help="add a reference song to the library")
    register.add_argument("path", metavar="PATH", help="audio file")
    register.add_argument("--title", required=True, help="song title")
    register.add_argument("--artist", default="", help="artist name")
    register.add_argument(
        "--on-duplicate",
        choices=("error", "skip"),
        default=None,
        help="when identical audio is registered: fail (exit 4) or keep the existing song",
    )

    identify = commands.add_parser("identify", help="identify a clip")
    identify.add_argument("path", metavar="PATH", help="audio file")
    identify.add_argument("--json", action="store_true", help="print the full result as JSON")
    identify.add_argument("--top", type=int, metavar="N", help="candidates to report")

    commands.add_parser("list", help="list registered songs")
    remove = commands.add_parser("remove", help="remove a song and its fingerprints")
    remove.add_argument("song_id", type=int, metavar="ID", help="song id")
    commands.add_parser("stats", help="show library statistics")
    commands.add_parser("verify", help="run the library integrity checks")
    return parser


# ------------------------------------------------------------------------ output
def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Left-aligned columns separated by two spaces; trailing spaces removed."""
    widths = [max(len(row[k]) for row in [header, *rows]) for k in range(len(header))]
    return [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in [header, *rows]
    ]


def _json_value(value: Any) -> Any:
    """Make ``dataclasses.asdict`` output JSON-ready: enums become their values."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    return value


def result_to_json(result: RecognitionResult) -> str:
    """Serialise a result as docs/07 section 10 specifies: ``asdict``, enums as strings.

    Args:
        result: The recognition result.

    Returns:
        Indented JSON text.
    """
    return json.dumps(_json_value(dataclasses.asdict(result)), indent=2)


def format_result(result: RecognitionResult) -> list[str]:
    """Format a result for people (the ``identify`` output without ``--json``).

    Args:
        result: The recognition result.

    Returns:
        Output lines.
    """
    d = result.diagnostics
    lines = [f"status: {result.status.value} ({d.reason})"]
    best = result.best
    if best is None:
        lines.append("match: none")
    else:
        by = f" by {best.artist}" if best.artist else ""
        lines.append(
            f'match: id={best.song_id} "{best.title}"{by}, offset {best.offset_seconds:.2f}s'
        )
        lines.append(
            f"confidence score: {best.confidence_score:.2f} ({CONFIDENCE_NOTE}); "
            f"votes {d.best_votes} vs runner-up {d.runner_up_votes}"
        )
    if result.candidates:
        rows = [
            [
                str(rank),
                str(c.song_id),
                str(c.votes),
                str(c.unique_landmarks),
                f"{c.offset_seconds:.2f}",
                c.title,
            ]
            for rank, c in enumerate(result.candidates, start=1)
        ]
        lines += _table(["rank", "id", "votes", "unique", "offset_s", "title"], rows)
    total = d.timings_ms.get("total")
    timing = f"; total {total:.0f} ms" if total is not None else ""
    lines.append(
        f"query: {result.query_duration_s:.1f}s; landmarks {d.n_query_landmarks}; "
        f"hash hits {d.n_hash_hits}; candidate songs {d.n_candidate_songs}{timing}"
    )
    return lines


def format_songs(songs: Sequence[Song]) -> list[str]:
    """Format the ``list`` table: id, title, artist, duration, fingerprints.

    Args:
        songs: Songs, in the order to print.

    Returns:
        Output lines; just the header for an empty library.
    """
    rows = [
        [str(s.id), s.title, s.artist, f"{s.duration_s:.1f}", str(s.n_fingerprints)] for s in songs
    ]
    return _table(["id", "title", "artist", "duration_s", "fingerprints"], rows)


# ------------------------------------------------------------------------ commands
def _register(engine: Recognizer, args: argparse.Namespace) -> int:
    before = engine.stats().n_songs
    song = engine.register_song(
        args.path, title=args.title, artist=args.artist, on_duplicate=args.on_duplicate
    )
    if engine.stats().n_songs == before:
        print(f'skipped: already registered as id={song.id} "{song.title}"')
    else:
        print(
            f'registered id={song.id} "{song.title}" '
            f"({song.n_fingerprints} fingerprints, {song.duration_s:.1f}s)"
        )
    return EXIT_OK


def _identify(engine: Recognizer, args: argparse.Namespace) -> int:
    result = engine.identify(args.path)
    print(result_to_json(result) if args.json else "\n".join(format_result(result)))
    return EXIT_OK


def _list(engine: Recognizer, args: argparse.Namespace) -> int:
    print("\n".join(format_songs(engine.list_songs())))
    return EXIT_OK


def _remove(engine: Recognizer, args: argparse.Namespace) -> int:
    engine.remove_song(args.song_id)
    print(f"removed id={args.song_id}")
    return EXIT_OK


def _stats(engine: Recognizer, args: argparse.Namespace) -> int:
    stats = engine.stats()
    for field in dataclasses.fields(stats):
        value = getattr(stats, field.name)
        shown = f"{value:.1f}" if isinstance(value, float) else str(value)
        print(f"{field.name}: {shown}")
    return EXIT_OK


def _verify(engine: Recognizer, args: argparse.Namespace) -> int:
    report = engine.verify()
    for check in report.checks:
        print(f"{check.name}: {'ok' if check.passed else 'FAILED'} ({check.detail})")
    failed = sum(not check.passed for check in report.checks)
    if report.ok:
        print(f"all {len(report.checks)} checks passed")
        return EXIT_OK
    print(f"{failed} of {len(report.checks)} checks failed")
    return EXIT_VERIFY_FAILED


COMMANDS: dict[str, Callable[[Recognizer, argparse.Namespace], int]] = {
    "register": _register,
    "identify": _identify,
    "list": _list,
    "remove": _remove,
    "stats": _stats,
    "verify": _verify,
}


# ------------------------------------------------------------------------ errors
def exit_code_for(exc: BaseException) -> int:
    """Map an exception to the docs/07 section 10 exit code.

    Args:
        exc: The exception a command raised.

    Returns:
        The exit code; :data:`EXIT_UNEXPECTED` for anything the engine does not define.
    """
    if isinstance(exc, DuplicateSongError):
        return EXIT_DUPLICATE
    if isinstance(exc, SongNotFoundError):
        return EXIT_NOT_FOUND
    if isinstance(exc, DatabaseError | ConfigurationError):
        return EXIT_DATABASE
    if isinstance(exc, AudioError | ProcessingError | FingerprintError):
        return EXIT_AUDIO
    return EXIT_UNEXPECTED


def _config(args: argparse.Namespace) -> EngineConfig:
    overrides: dict[str, dict[str, Any]] = {}
    if args.db is not None:
        overrides["library"] = {"db_path": args.db}
    if getattr(args, "top", None) is not None:
        overrides["matching"] = {"top_k": args.top}
    return load_config(args.config, overrides=overrides)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface.

    Args:
        argv: Arguments without the program name; ``sys.argv[1:]`` when ``None``.

    Returns:
        The process exit code (docs/07 section 10). With no command, prints the help and
        returns 0.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return EXIT_OK
    if args.command == "register" and not args.title.strip():
        parser.error(MSG_BLANK_TITLE)
    if args.command == "identify" and args.top is not None and args.top < 1:
        parser.error(MSG_BAD_TOP)
    try:
        setup_logging(args.log_level, default="WARNING")
    except ConfigurationError as exc:
        parser.error(str(exc))

    try:
        from sonic_fingerprint.engine import Recognizer  # imported here to keep --help fast

        with Recognizer.open(_config(args)) as engine:
            return COMMANDS[args.command](engine, args)
    except Exception as exc:  # the CLI turns every failure into one line
        code = exit_code_for(exc)
        message = (
            str(exc)
            if code != EXIT_UNEXPECTED
            else MSG_UNEXPECTED.format(kind=type(exc).__name__, message=exc)
        )
        log.debug("command %s failed", args.command, exc_info=True)
        print(f"error: {message}", file=sys.stderr)
        return code
