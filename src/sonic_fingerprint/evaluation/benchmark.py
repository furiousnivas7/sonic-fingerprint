"""Latency timing, index-versus-scan parity, and the run environment (docs/08 section 8).

Timings follow the docs/08 section 8 protocol: ``time.perf_counter``, warm-up runs
discarded, then at least :data:`TIMED_RUNS` timed runs summarised by
:func:`~sonic_fingerprint.evaluation.metrics.latency_summary`. Timings are reported next to
accuracy, never inside it, so re-running a scenario reproduces its accuracy exactly.

:func:`compare_lookups` is the EV-08 / EXP-09 check: indexed lookup and the linear-scan
baseline must return identical rows for every query, and their times are compared.
"""

from __future__ import annotations

import os
import platform
import sqlite3
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import metadata

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.evaluation.metrics import LatencySummary, latency_summary
from sonic_fingerprint.models import HashHits, HashIndex

WARMUP_RUNS = 3
"""Runs discarded before timing (docs/08 section 8)."""

TIMED_RUNS = 30
"""Timed runs per measurement, at least (docs/08 section 8)."""

_MS_PER_S = 1000.0
_PACKAGES = ("numpy", "scipy", "soundfile")

MSG_BAD_RUNS = "warmup must be >= 0 and runs >= 1, got warmup={warmup}, runs={runs}"
MSG_NO_QUERIES = "compare_lookups needs at least one query"


def time_calls(
    call: Callable[[], object], *, warmup: int = WARMUP_RUNS, runs: int = TIMED_RUNS
) -> LatencySummary:
    """Time ``call`` after discarding ``warmup`` runs.

    Args:
        call: The work to time; its result is ignored.
        warmup: Runs discarded first.
        runs: Timed runs.

    Returns:
        Milliseconds per run.

    Raises:
        ValueError: ``warmup < 0`` or ``runs < 1``.
    """
    if warmup < 0 or runs < 1:
        raise ValueError(MSG_BAD_RUNS.format(warmup=warmup, runs=runs))
    for _ in range(warmup):
        call()
    timings: list[float] = []
    for _ in range(runs):
        started = time.perf_counter()
        call()
        timings.append((time.perf_counter() - started) * _MS_PER_S)
    return latency_summary(timings)


def stage_latencies(timings: Sequence[Mapping[str, float]]) -> dict[str, LatencySummary]:
    """Summarise each stage over many identifications' ``diagnostics.timings_ms``.

    Args:
        timings: One mapping per query, stage name to milliseconds.

    Returns:
        Stage name to its summary, for every stage that appears; stages in first-seen order.
    """
    stages: dict[str, list[float]] = {}
    for entry in timings:
        for stage, value in entry.items():
            stages.setdefault(stage, []).append(value)
    return {stage: latency_summary(values) for stage, values in stages.items()}


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Indexed lookup against the linear-scan baseline (EV-08 / EXP-09).

    Attributes:
        n_queries: Queries compared.
        n_mismatched: Queries whose two results differ in any row; must be 0.
        indexed_ms: Time per indexed lookup.
        linear_ms: Time per linear scan.
        speedup: ``linear_ms.median / indexed_ms.median``.
    """

    n_queries: int
    n_mismatched: int
    indexed_ms: LatencySummary
    linear_ms: LatencySummary
    speedup: float


def same_hits(first: HashHits, second: HashHits) -> bool:
    """Whether two lookups returned exactly the same rows in the same order."""
    return all(
        np.array_equal(a, b)
        for a, b in (
            (first.hashes, second.hashes),
            (first.song_ids, second.song_ids),
            (first.anchor_frames, second.anchor_frames),
        )
    )


def compare_lookups(
    indexed: HashIndex, linear: HashIndex, queries: Sequence[npt.NDArray[np.int64]]
) -> ParityReport:
    """Look every query up both ways, check the rows are identical, and time both.

    The first query is looked up once both ways before timing, to warm caches.

    Args:
        indexed: The repository (indexed lookup).
        linear: The linear-scan baseline over the same rows.
        queries: Query hash arrays.

    Returns:
        The comparison.

    Raises:
        ValueError: No queries.
    """
    if not queries:
        raise ValueError(MSG_NO_QUERIES)
    indexed.lookup(queries[0])
    linear.lookup(queries[0])
    fast: list[float] = []
    slow: list[float] = []
    mismatched = 0
    for hashes in queries:
        started = time.perf_counter()
        first = indexed.lookup(hashes)
        fast.append((time.perf_counter() - started) * _MS_PER_S)
        started = time.perf_counter()
        second = linear.lookup(hashes)
        slow.append((time.perf_counter() - started) * _MS_PER_S)
        mismatched += not same_hits(first, second)
    indexed_ms, linear_ms = latency_summary(fast), latency_summary(slow)
    return ParityReport(
        n_queries=len(queries),
        n_mismatched=mismatched,
        indexed_ms=indexed_ms,
        linear_ms=linear_ms,
        speedup=linear_ms.median / indexed_ms.median if indexed_ms.median > 0 else float("inf"),
    )


def environment() -> dict[str, str | int | None]:
    """Versions and machine facts recorded in every result file (docs/08 section 8).

    No host name or user name is recorded. ``memory_bytes`` is ``None`` where the system
    does not report it. The CPU model is not recorded: ``platform.processor()`` may start
    a ``uname`` process, and the package runs no program but ffmpeg (docs/03 section 11).

    Returns:
        Python, NumPy, SciPy, soundfile and SQLite versions; machine architecture, OS,
        CPU count and physical memory.
    """
    facts: dict[str, str | int | None] = {"python": platform.python_version()}
    for package in _PACKAGES:
        try:
            facts[package] = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover - all three are required
            facts[package] = None
    facts["sqlite"] = sqlite3.sqlite_version
    facts["machine"] = platform.machine()
    mac_release = platform.mac_ver()[0]  # reads a system file; "" outside macOS
    facts["os"] = (
        f"macOS {mac_release}" if mac_release else f"{platform.system()} {platform.release()}"
    )
    facts["implementation"] = sys.implementation.name
    facts["cpu_count"] = os.cpu_count()
    facts["memory_bytes"] = _memory_bytes()
    return facts


def _memory_bytes() -> int | None:
    """Physical memory from ``sysconf`` (macOS, Linux); ``None`` elsewhere."""
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):  # pragma: no cover - platform dependent
        return None
