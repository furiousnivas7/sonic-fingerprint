"""Phase 09 robustness report on synthetic audio (scenario SYN-ROBUST; docs/08 sections 5, 7, 8).

Run with ``python experiments/robustness_report.py``. A 100-song synthetic library is built
in a temporary folder through ``Recognizer``; 5 s excerpts are degraded with
``evaluation.augment`` and identified. The table is printed and a result file is written to
``experiments/results/SYN-ROBUST_synthetic_<UTC>_<gitsha>.json`` (docs/08 section 8 layout).

**Synthetic audio only.** ``make_song`` is not music: these numbers check that each
condition is handled and show how the candidate thresholds behave; they are not accuracy
claims about real recordings and they calibrate nothing (docs/05 section 10.3, EXP-07 in
Phase 10). The confidence score is a heuristic, not a probability.

Conditions mirror the EV scenarios that Phase 10 runs on real music: clip length (EV-01),
white and pink noise (EV-02), gain and clipping (EV-03), MP3 re-encoding at 44.1 kHz (EV-04;
skipped without ffmpeg), a 300-3 400 Hz phone band (EV-05), and unknown clips (EV-06).
Reverb and speed changes come with their scenarios in Phase 10.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy
import soundfile as sf

from sonic_fingerprint import EngineConfig, MatchStatus, Recognizer
from sonic_fingerprint.evaluation.augment import add_noise, apply_gain, bandpass, crop, reencode_mp3
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import AudioData, AudioMetadata, RecognitionResult

SCENARIO = "SYN-ROBUST"
POOL = "synthetic"
RESULT_SCHEMA_VERSION = 1  # docs/08 section 8
CONFIG = EngineConfig()
RATE = CONFIG.fingerprint.sample_rate
HOP = CONFIG.fingerprint.hop_length
CODEC_RATE = 44_100  # MPEG audio caps the bitrate below 32 kHz (docs/08 section 7)
LIBRARY_SEED_BASE = 2000  # songs 2000..2099, as in the Phase 08 report
UNKNOWN_SEED_BASE = 9000  # never used for library songs
SONG_S = 30.0
QUERY_S = 5.0
LENGTHS_S = (10.0, 3.0, 2.0)  # EV-01, besides the 5 s baseline
SNRS_DB = (20.0, 10.0, 5.0, 0.0)  # EV-02
GAINS_DB = (-30.0, -20.0, -10.0)  # EV-03 (0 dB is the clean baseline)
CLIP_GAIN_DB = 6.0  # EV-03, with hard clipping
MP3_KBPS = (128, 64)  # EV-04
PHONE_BAND_HZ = (300.0, 3400.0)  # EV-05

Transform = Callable[[npt.NDArray[np.float32], np.random.Generator], npt.NDArray[np.float32]]


@dataclasses.dataclass(frozen=True)
class Condition:
    """One degradation applied to every query of a run."""

    name: str
    scenario: str
    length_s: float = QUERY_S
    transform: Transform | None = None
    codec_kbps: int | None = None  # re-encode at CODEC_RATE instead of transforming


def _conditions() -> list[Condition]:
    conditions = [Condition("clean 5 s", "EV-01")]
    conditions += [Condition(f"clean {s:.0f} s", "EV-01", length_s=s) for s in LENGTHS_S]
    for kind in ("white", "pink"):
        for snr in SNRS_DB:
            conditions.append(
                Condition(
                    f"{kind} noise {snr:.0f} dB",
                    "EV-02",
                    transform=lambda x, rng, k=kind, s=snr: add_noise(x, s, k, rng),
                )
            )
    for gain in GAINS_DB:
        conditions.append(
            Condition(
                f"gain {gain:+.0f} dB", "EV-03", transform=lambda x, rng, g=gain: apply_gain(x, g)
            )
        )
    conditions.append(
        Condition(
            f"gain {CLIP_GAIN_DB:+.0f} dB clipped",
            "EV-03",
            transform=lambda x, rng: apply_gain(x, CLIP_GAIN_DB, clip=True),
        )
    )
    conditions += [Condition(f"mp3 {k} kbps", "EV-04", codec_kbps=k) for k in MP3_KBPS]
    low, high = PHONE_BAND_HZ
    conditions.append(
        Condition(
            f"phone band {low:.0f}-{high:.0f} Hz",
            "EV-05",
            transform=lambda x, rng: bandpass(x, RATE, low, high),
        )
    )
    return conditions


def _audio(x: npt.NDArray[np.float32], rate: int = RATE) -> AudioData:
    samples = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 1)
    samples.flags.writeable = False
    n = samples.shape[0]
    metadata = AudioMetadata(
        "WAV", "FLOAT", rate, 1, n, n / rate, samples.nbytes,
        hashlib.sha256(samples.tobytes()).hexdigest(), "query",
    )  # fmt: skip
    return AudioData(samples=samples, sample_rate=rate, metadata=metadata)


def _summarise(
    results: list[RecognitionResult], truth: list[int | None], starts: list[float]
) -> dict[str, Any]:
    """Counts per docs/08 section 4.1 outcome; offsets compared in frames."""
    status = {s.value: sum(r.status is s for r in results) for s in MatchStatus}
    correct = [
        r.best is not None and t is not None and r.best.song_id == t
        for r, t in zip(results, truth, strict=True)
    ]
    wrong = sum(r.best is not None and not c for r, c in zip(results, correct, strict=True))
    errors = [
        abs(r.best.offset_frames - start * RATE / HOP)
        for r, c, start in zip(results, correct, starts, strict=True)
        if c and r.best is not None
    ]
    votes = [r.diagnostics.best_votes for r in results]
    return {
        "n": len(results),
        "correct": sum(correct),
        "misidentified": wrong,
        "status": status,
        "best_votes": {"min": min(votes), "median": statistics.median(votes), "max": max(votes)},
        "max_offset_error_frames": round(max(errors), 3) if errors else None,
    }


def _git() -> tuple[str, bool]:
    repo = Path(__file__).resolve().parents[1]

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=False
        ).stdout.strip()

    return git("rev-parse", "--short", "HEAD") or "unknown", bool(git("status", "--porcelain"))


def main() -> int:
    """Build the library, run every condition, print the table, and write the result file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--songs", type=int, default=100, help="library size (default 100)")
    parser.add_argument("--seed", type=int, default=0, help="seed for starts and noise")
    default_out = Path(__file__).resolve().parent / "results"
    parser.add_argument("--out", type=Path, default=default_out, help="result folder")
    args = parser.parse_args()
    print("Synthetic audio only: not evidence about real music (docs/08 section 6.6).\n")

    seeds = [LIBRARY_SEED_BASE + k for k in range(args.songs)]
    songs = {seed: make_song(seed, SONG_S, RATE) for seed in seeds}
    has_ffmpeg = shutil.which("ffmpeg") is not None
    results: dict[str, Any] = {}
    rows: list[tuple[str, str]] = []

    with (
        tempfile.TemporaryDirectory() as folder,
        Recognizer.open(CONFIG, db_path=Path(folder) / "library.sqlite3") as engine,
    ):
        ids = {}
        for seed, samples in songs.items():
            path = Path(folder) / f"{seed}.wav"
            sf.write(path, samples, RATE, subtype="FLOAT")
            ids[seed] = engine.register_song(path, title=f"seed {seed}").id
            path.unlink()

        for index, condition in enumerate(_conditions()):
            if condition.codec_kbps is not None and not has_ffmpeg:
                results[condition.name] = {"scenario": condition.scenario, "skipped": "no ffmpeg"}
                rows.append((condition.name, "skipped (no ffmpeg)"))
                continue
            rng = np.random.default_rng([args.seed, index])
            found, truth, starts = [], [], []
            n = round(condition.length_s * RATE)
            for seed, samples in songs.items():
                start = int(rng.integers(0, samples.size - n + 1))
                if condition.codec_kbps is None:
                    clip = crop(samples, RATE, start, condition.length_s)
                    if condition.transform is not None:
                        clip = condition.transform(clip, rng)
                    found.append(engine.identify_audio(_audio(clip)))
                else:  # the same notes at 44.1 kHz, so the bitrate is honoured
                    factor = CODEC_RATE // RATE
                    full = make_song(seed, SONG_S, CODEC_RATE)
                    clip = crop(full, CODEC_RATE, start * factor, condition.length_s)
                    coded = reencode_mp3(clip, CODEC_RATE, condition.codec_kbps)
                    found.append(engine.identify_audio(_audio(coded, CODEC_RATE)))
                truth.append(ids[seed])
                starts.append(start / RATE)
            summary = _summarise(found, truth, starts)
            results[condition.name] = {"scenario": condition.scenario, **summary}
            rows.append((condition.name, _row(summary)))

        unknown_rng = np.random.default_rng([args.seed, len(_conditions())])
        for label, noisy in (("unknown clips", False), ("unknown clips, white noise 10 dB", True)):
            found = []
            for k in range(args.songs):
                clip = make_song(UNKNOWN_SEED_BASE + k, QUERY_S, RATE)
                if noisy:
                    clip = add_noise(clip, 10.0, "white", unknown_rng)
                found.append(engine.identify_audio(_audio(clip)))
            summary = _summarise(found, [None] * len(found), [0.0] * len(found))
            summary["false_accepts"] = summary.pop("misidentified")
            summary.pop("correct")
            results[label] = {"scenario": "EV-06", **summary}
            rows.append((label, f"false accepts {summary['false_accepts']}/{summary['n']}, "
                                f"best votes max {summary['best_votes']['max']}"))  # fmt: skip

    print(f"Library: {len(songs)} synthetic songs x {SONG_S:.0f} s; queries {QUERY_S:.0f} s "
          f"unless stated; thresholds min_votes {CONFIG.matching.min_votes}, strong_votes "
          f"{CONFIG.matching.strong_votes}, min_ratio {CONFIG.matching.min_ratio}\n")  # fmt: skip
    width = max(len(name) for name, _ in rows)
    for name, text in rows:
        print(f"  {name:<{width}}  {text}")

    sha, dirty = _git()
    created = dt.datetime.now(dt.UTC)
    record = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "scenario": SCENARIO,
        "pool": POOL,
        "seed": args.seed,
        "git_sha": sha,
        "dirty": dirty,
        "created_at": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Synthetic audio (make_song); not evidence about real music. Calibrates nothing.",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "soundfile": sf.__version__,
            "sqlite": sqlite3.sqlite_version,
            "machine": platform.machine(),
            "os": platform.platform(terse=True),
            "ffmpeg": has_ffmpeg,
        },
        "fingerprint_config": dataclasses.asdict(CONFIG.fingerprint),
        "fingerprint_config_id": CONFIG.fingerprint.config_id,
        "matching_config": dataclasses.asdict(CONFIG.matching),
        "dataset": {
            "kind": "synthetic make_song",
            "library_seeds": [seeds[0], seeds[-1]],
            "n_library": len(songs),
            "song_s": SONG_S,
            "unknown_seeds": [UNKNOWN_SEED_BASE, UNKNOWN_SEED_BASE + args.songs - 1],
            "n_unknown": args.songs,
        },
        "results": results,
        "input_rejected": 0,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{SCENARIO}_{POOL}_{created.strftime('%Y%m%dT%H%M%SZ')}_{sha}.json"
    path = args.out / name
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"\nResult file: {path}")
    return 0


def _row(summary: dict[str, Any]) -> str:
    status = summary["status"]
    return (
        f"correct {summary['correct']:3d}/{summary['n']}  "
        f"strong/weak/none {status['STRONG_MATCH']:3d}/{status['WEAK_MATCH']:3d}/"
        f"{status['NO_MATCH']:3d}  wrong {summary['misidentified']}  "
        f"votes median {summary['best_votes']['median']:.0f} min {summary['best_votes']['min']}"
    )


if __name__ == "__main__":
    sys.exit(main())
