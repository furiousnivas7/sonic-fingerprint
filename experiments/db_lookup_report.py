"""Phase 07 report: build rate, storage, and indexed vs linear lookup (docs/06 sections 4, 9).

Run with ``python experiments/db_lookup_report.py``. The database is built in a temporary
folder and deleted afterwards; nothing is written to the repository.

All audio is generated in code by ``evaluation.synthetic.make_song``. **These numbers
describe synthetic audio on this machine only.** They check that the index is used and
give first orders of magnitude; Phase 10 measures real music (EV-08, EXP-09).

Printed:

1. Time to register a 100-song library (fingerprinting excluded) and rows per second.
2. Database size per stored row, next to the docs/06 section 9 estimate.
3. The query plans of the indexed and the linear lookup statements.
4. Lookup time of 5 s excerpts, indexed vs linear, and whether both return the same rows.
5. Time to remove one song (cascade) and the integrity check.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sonic_fingerprint import AudioConfig, FingerprintConfig, FingerprintGenerator, LibraryConfig
from sonic_fingerprint.database.repository import (
    LOOKUP_LINEAR_SQL,
    LOOKUP_SQL,
    FingerprintRepository,
)
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import AudioData, AudioMetadata, Fingerprint, HashHits

CONFIG = FingerprintConfig()
LIBRARY = LibraryConfig()
GENERATOR = FingerprintGenerator(CONFIG, AudioConfig())
RATE = CONFIG.sample_rate
LIBRARY_SEEDS = range(1000, 1100)  # 100 songs, the same library as the Phase 06 report
SONG_S = 40.0
QUERY_SONGS = 20  # excerpts are cut from the first 20 library songs
QUERY_S = 5.0  # the docs/01 query length
QUERY_START_S = 12.0
TIMING_REPEATS = 3
DESIGN_BYTES_PER_ROW = 55  # docs/06 section 9 rough estimate (table + two indexes)


def _audio(x: npt.NDArray[np.float32], name: str) -> AudioData:
    samples = x.reshape(-1, 1).copy()
    samples.flags.writeable = False
    metadata = AudioMetadata(
        format="WAV",
        subtype="FLOAT",
        sample_rate=RATE,
        n_channels=1,
        n_samples=len(samples),
        duration_s=len(samples) / RATE,
        file_size_bytes=samples.nbytes,
        content_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
        source_name=name,
    )
    return AudioData(samples=samples, sample_rate=RATE, metadata=metadata)


def _build(repo: FingerprintRepository) -> list[npt.NDArray[np.float32]]:
    songs = [make_song(seed, SONG_S, RATE) for seed in LIBRARY_SEEDS]
    audio = [_audio(x, f"song {seed}") for x, seed in zip(songs, LIBRARY_SEEDS, strict=True)]
    fingerprints = [GENERATOR.generate(a) for a in audio]
    start = time.perf_counter()
    for a, fp, seed in zip(audio, fingerprints, LIBRARY_SEEDS, strict=True):
        repo.add_song(
            title=f"Synthetic {seed}",
            artist="make_song",
            file_path=None,
            duration_s=a.metadata.duration_s,
            content_sha256=a.metadata.content_sha256,
            fingerprint=fp,
        )
    seconds = time.perf_counter() - start
    rows = sum(len(fp) for fp in fingerprints)
    print(f"1. Registered {len(fingerprints)} songs x {SONG_S:.0f} s: {rows:,} rows")
    print(f"   {seconds:.2f} s in add_song, {rows / seconds:,.0f} rows/s (fingerprinting excluded)")
    return songs


def _report_size(repo: FingerprintRepository) -> None:
    stats = repo.stats()
    size = stats.db_size_bytes or 0
    print(f"\n2. Database {size / 1e6:.1f} MB for {stats.n_fingerprints:,} rows:")
    print(
        f"   {size / stats.n_fingerprints:.1f} B per row "
        f"(docs/06 section 9 estimate: about {DESIGN_BYTES_PER_ROW})"
    )


def _report_plans(repo: FingerprintRepository) -> None:
    print("\n3. Query plans")
    for label, template in (("indexed", LOOKUP_SQL), ("linear ", LOOKUP_LINEAR_SQL)):
        sql = "EXPLAIN QUERY PLAN " + template.format(placeholders="?,?")
        plan = " | ".join(str(row[-1]) for row in repo._conn.execute(sql, (1, 2)))
        print(f"   {label}: {plan}")


def _timed(
    lookup: Callable[[npt.NDArray[np.uint32]], HashHits], hashes: npt.NDArray[np.uint32]
) -> tuple[float, HashHits]:
    """Return the median time in ms of ``TIMING_REPEATS`` lookups, and the last result."""
    times = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        hits = lookup(hashes)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1e3, hits


def _same(a: HashHits, b: HashHits) -> bool:
    return all(
        np.array_equal(getattr(a, name), getattr(b, name))
        for name in ("hashes", "song_ids", "anchor_frames")
    )


def _report_lookup(repo: FingerprintRepository, songs: list[npt.NDArray[np.float32]]) -> None:
    first, last = round(QUERY_START_S * RATE), round((QUERY_START_S + QUERY_S) * RATE)
    queries: list[Fingerprint] = [
        GENERATOR.generate(_audio(x[first:last], f"excerpt {i}"))
        for i, x in enumerate(songs[:QUERY_SONGS])
    ]
    indexed_ms, linear_ms, n_hashes, n_rows, identical = [], [], [], [], True
    for fp in queries:
        t_index, hits = _timed(repo.lookup, fp.hashes)
        t_linear, hits_linear = _timed(repo.lookup_linear, fp.hashes)
        indexed_ms.append(t_index)
        linear_ms.append(t_linear)
        n_hashes.append(np.unique(fp.hashes).size)
        n_rows.append(hits.hashes.size)
        identical = identical and _same(hits, hits_linear)
    print(
        f"\n4. Lookup of {len(queries)} excerpts of {QUERY_S:.0f} s "
        f"(median of {TIMING_REPEATS} runs each)"
    )
    print(
        f"   distinct query hashes: median {statistics.median(n_hashes):.0f}; "
        f"rows returned: median {statistics.median(n_rows):.0f}"
    )
    print(
        f"   indexed: median {statistics.median(indexed_ms):.2f} ms, max {max(indexed_ms):.2f} ms"
    )
    print(f"   linear:  median {statistics.median(linear_ms):.2f} ms, max {max(linear_ms):.2f} ms")
    ratio = statistics.median(linear_ms) / statistics.median(indexed_ms)
    print(f"   linear / indexed: {ratio:.0f}x; identical rows in every query: {identical}")


def _report_remove(repo: FingerprintRepository) -> None:
    victim = repo.list_songs()[0]
    start = time.perf_counter()
    repo.remove_song(victim.id)
    removed_ms = (time.perf_counter() - start) * 1e3
    report = repo.verify_integrity()
    print(
        f"\n5. Removed song {victim.id} ({victim.n_fingerprints:,} rows) in {removed_ms:.1f} ms; "
        f"integrity check ok: {report.ok}"
    )


def main() -> int:
    """Build a synthetic library in a temporary folder and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    print("Synthetic audio only: not evidence about real music (docs/08 section 6.6).\n")
    with (
        tempfile.TemporaryDirectory() as folder,
        FingerprintRepository.open(Path(folder) / "library.sqlite3", CONFIG, LIBRARY) as repo,
    ):
        songs = _build(repo)
        _report_size(repo)
        _report_plans(repo)
        _report_lookup(repo, songs)
        _report_remove(repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
