"""Phase 08 report: recognition of known and unknown synthetic clips (docs/05 sections 9-10).

Run with ``python experiments/match_report.py``. The library is built in a temporary
folder through ``Recognizer`` and deleted afterwards; nothing is written to the repository.

All audio is generated in code by ``evaluation.synthetic.make_song``. **These numbers
describe synthetic audio on this machine only.** They check that matching works and show
the margins of the candidate thresholds; they are not accuracy claims. The thresholds are
calibrated on real music in Phase 10 (EXP-07); nothing here changes them.

Printed:

1. Known 5 s excerpts (random sample offsets) of a 100-song library: top-1 hits, status
   counts, best and runner-up votes, and the offset error in frames.
2. Unknown 5 s clips (seeds outside the library): status counts and the best vote, the
   "chance votes" that ``min_votes`` must stay above.
3. Per-stage timings (median and maximum, milliseconds) of ``Recognizer.identify_audio``.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from sonic_fingerprint import EngineConfig, MatchStatus, Recognizer
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import AudioData, AudioMetadata, RecognitionResult

CONFIG = EngineConfig()
RATE = CONFIG.fingerprint.sample_rate
HOP = CONFIG.fingerprint.hop_length
LIBRARY_SEEDS = range(2000, 2100)  # 100 songs, as in the Phase 08 plan's prototype
SONG_S = 30.0
QUERY_S = 5.0  # the docs/01 query length
KNOWN_QUERIES = 100  # one excerpt of each library song
UNKNOWN_SEEDS = range(9000, 9100)
RANDOM_SEED = 0


def _audio(x: npt.NDArray[np.float32], name: str) -> AudioData:
    samples = x.reshape(-1, 1).copy()
    samples.flags.writeable = False
    metadata = AudioMetadata(
        format="WAV",
        subtype="FLOAT",
        sample_rate=RATE,
        n_channels=1,
        n_samples=samples.shape[0],
        duration_s=samples.shape[0] / RATE,
        file_size_bytes=samples.nbytes,
        content_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
        source_name=name,
    )
    return AudioData(samples=samples, sample_rate=RATE, metadata=metadata)


def _register(
    engine: Recognizer, songs: dict[int, npt.NDArray[np.float32]], folder: Path
) -> dict[int, int]:
    """Write each song as a WAV file in ``folder`` and register it; return seed -> song id."""
    ids = {}
    for seed, samples in songs.items():
        path = folder / f"seed{seed}.wav"
        sf.write(path, samples, RATE, subtype="FLOAT")
        ids[seed] = engine.register_song(path, title=f"seed {seed}").id
    return ids


def _status_counts(results: list[RecognitionResult]) -> str:
    counts = Counter(r.status.value for r in results)
    return ", ".join(f"{status.value} {counts.get(status.value, 0)}" for status in MatchStatus)


def _summary(values: list[float]) -> str:
    return f"min {min(values):.0f}, median {statistics.median(values):.0f}, max {max(values):.0f}"


def main() -> int:
    """Build the library, run the queries, and print the report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    print("Synthetic audio only: not evidence about real music (docs/08 section 6.6).\n")
    matching = CONFIG.matching
    print(
        f"Thresholds (candidates, docs/05 section 12): min_votes {matching.min_votes}, "
        f"strong_votes {matching.strong_votes}, min_ratio {matching.min_ratio}, "
        f"offset_tolerance_frames {matching.offset_tolerance_frames}\n"
    )
    rng = np.random.default_rng(RANDOM_SEED)
    n_query = round(QUERY_S * RATE)
    songs = {seed: make_song(seed, SONG_S, RATE) for seed in LIBRARY_SEEDS}

    with (
        tempfile.TemporaryDirectory() as folder,
        Recognizer.open(CONFIG, db_path=Path(folder) / "library.sqlite3") as engine,
    ):
        ids = _register(engine, songs, Path(folder))
        known: list[RecognitionResult] = []
        correct, errors = 0, []
        for seed in list(songs)[:KNOWN_QUERIES]:
            start = int(rng.integers(0, songs[seed].size - n_query))
            clip = songs[seed][start : start + n_query]
            result = engine.identify_audio(_audio(clip, f"known {seed}"))
            known.append(result)
            if result.best is not None and result.best.song_id == ids[seed]:
                correct += 1
                errors.append(abs(result.best.offset_frames - start / HOP))
        unknown = [
            engine.identify_audio(_audio(make_song(seed, QUERY_S, RATE), f"unknown {seed}"))
            for seed in UNKNOWN_SEEDS
        ]
        stats = engine.stats()

    print(f"Library: {stats.n_songs} songs x {SONG_S:.0f} s, {stats.n_fingerprints:,} rows\n")
    print(f"1. Known {QUERY_S:.0f} s excerpts ({len(known)}): top-1 correct {correct}/{len(known)}")
    print(f"   status: {_status_counts(known)}")
    print(f"   best votes: {_summary([r.diagnostics.best_votes for r in known])}")
    print(f"   runner-up votes: {_summary([r.diagnostics.runner_up_votes for r in known])}")
    if errors:
        print(f"   offset error (frames, correct ones): max {max(errors):.2f}")

    chance = [r.diagnostics.best_votes for r in unknown]
    print(f"\n2. Unknown {QUERY_S:.0f} s clips ({len(unknown)})")
    print(f"   status: {_status_counts(unknown)}")
    print(f"   best (chance) votes: {_summary(chance)}; p99 {np.percentile(chance, 99):.0f}")
    above = sum(v >= matching.min_votes for v in chance)
    print(f"   clips at or above min_votes ({matching.min_votes}): {above} of {len(chance)}")

    print("\n3. Stage timings of identify_audio (ms, all queries)")
    every = known + unknown
    for stage in every[0].diagnostics.timings_ms:
        times = [r.diagnostics.timings_ms[stage] for r in every]
        print(f"   {stage:<10} median {statistics.median(times):6.2f}, max {max(times):6.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
