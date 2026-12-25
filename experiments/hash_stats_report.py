"""Phase 06 report: landmark rate, hash sharing, and posting lists (docs/05 sections 6-7).

Run with ``python experiments/hash_stats_report.py --out PATH.png``. The output path is
required, so the image never lands in the repository by accident; it is not committed
(CLAUDE.md, Git).

All input is generated in code by ``evaluation.synthetic.make_song``. **These numbers
describe synthetic audio only.** They check the fingerprint layer's plumbing and give
first orders of magnitude; they are not evidence about real music, where Phase 10
measures the same statistics (docs/08 section 4.3).

Printed:

1. Landmarks per second and per peak with the default configuration, per seed.
2. Pairwise shared-hash fraction between different songs (the T-FP-14 measurement).
3. Posting-list statistics of a 100-song library (``evaluation.metrics.posting_stats``),
   the largest hash, and the serialised size of a fingerprint.
4. Fingerprint rows and storage for the docs/06 section 9 library sizes, at the measured
   landmark rate next to the design estimate.
5. Time to pair and hash the peaks of a 600 s song.

The figure shows landmarks over the spectrogram of the first seconds of one song.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sonic_fingerprint import AudioConfig, FingerprintConfig, FingerprintGenerator
from sonic_fingerprint.evaluation.metrics import posting_stats
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.hashing import generate_landmarks
from sonic_fingerprint.models import AnalysisArtifacts, AudioData, AudioMetadata

CONFIG = FingerprintConfig()
GENERATOR = FingerprintGenerator(CONFIG, AudioConfig())
RATE = CONFIG.sample_rate
RATE_SEEDS = (0, 1, 2, 3, 4)
RATE_SONG_S = 30.0
SHARE_SEEDS = range(100, 120)  # 20 songs, as in T-FP-14
SHARE_SONG_S = 30.0
LIBRARY_SEEDS = range(1000, 1100)  # 100 songs
LIBRARY_SONG_S = 40.0
LONG_SONG_S = 600.0
TIMING_REPEATS = 5
DESIGN_LANDMARKS_PER_S = 84.3  # docs/05 Appendix A prototype, used by docs/06 section 9
BYTES_PER_ROW = 55  # docs/06 section 9 rough estimate (table + two indexes)
PROJECTION_LIBRARIES = (100, 500, 1000)  # songs, as in docs/06 section 9
PROJECTION_SONG_S = 200.0
FIGURE_SONG_S = 6.0
FIGURE_MAX_HZ = 3000.0  # the synthetic notes and their harmonics lie below this
FIGURE_MAX_LANDMARKS = 150
FIGURE_SIZE_IN = (11.0, 5.5)
FIGURE_DPI = 120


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


def _analyze(seed: int, duration_s: float) -> AnalysisArtifacts:
    return GENERATOR.analyze(_audio(make_song(seed, duration_s, RATE), f"song {seed}"))


def _report_rate() -> float:
    print(f"1. Landmark rate, {RATE_SONG_S:.0f} s synthetic songs, default configuration")
    total_landmarks, total_s = 0, 0.0
    for seed in RATE_SEEDS:
        art = _analyze(seed, RATE_SONG_S)
        n, n_peaks, seconds = len(art.fingerprint), len(art.peaks), art.prepared.duration_s
        total_landmarks, total_s = total_landmarks + n, total_s + seconds
        print(
            f"   seed {seed}: {n_peaks:4d} peaks, {n:5d} landmarks; {n / seconds:5.1f}/s, "
            f"{n / n_peaks:.2f} per peak (fan_out {CONFIG.fan_out})"
        )
    rate = total_landmarks / total_s
    print(
        f"   mean {rate:.1f} landmarks/s (docs/05 Appendix A prototype: {DESIGN_LANDMARKS_PER_S})"
    )
    return rate


def _report_sharing() -> None:
    distinct = [np.unique(_analyze(seed, SHARE_SONG_S).fingerprint.hashes) for seed in SHARE_SEEDS]
    shares = [
        len(np.intersect1d(a, b)) / len(a)
        for i, a in enumerate(distinct)
        for j, b in enumerate(distinct)
        if i != j
    ]
    print(
        f"\n2. Shared-hash fraction between different songs "
        f"({len(distinct)} songs x {SHARE_SONG_S:.0f} s, {len(shares)} ordered pairs)"
    )
    print(
        f"   mean {np.mean(shares):.2%}, p95 {np.percentile(shares, 95):.2%}, "
        f"max {np.max(shares):.2%} (T-FP-14: mean < 2 %, every pair < 5 %)"
    )


def _report_library() -> None:
    start = time.perf_counter()
    fingerprints = [_analyze(seed, LIBRARY_SONG_S).fingerprint for seed in LIBRARY_SEEDS]
    elapsed = time.perf_counter() - start
    hashes = np.concatenate([fp.hashes for fp in fingerprints])
    songs = np.concatenate([np.full(len(fp), i) for i, fp in enumerate(fingerprints)])
    stats = posting_stats(hashes, songs)
    print(
        f"\n3. Library of {len(fingerprints)} songs x {LIBRARY_SONG_S:.0f} s "
        f"({elapsed:.1f} s to build)"
    )
    print(f"   rows {stats.n_rows}, distinct hashes {stats.n_distinct_hashes}")
    print(
        f"   postings per hash: mean {stats.mean_postings:.3f}, p50 {stats.p50_postings}, "
        f"p99 {stats.p99_postings}, max {stats.max_postings}"
    )
    print(f"   hashes in >= 2 songs: {stats.share_hashes_multi_song:.2%}")
    width = 2 * CONFIG.freq_bits + CONFIG.dt_bits
    print(f"   largest hash {int(hashes.max())} (< 2**{width} = {2**width})")
    sizes = [len(fp.to_bytes()) / len(fp) for fp in fingerprints]
    print(f"   serialised fingerprint: {np.mean(sizes):.1f} bytes per landmark (mean)")


def _report_projection(rate: float) -> None:
    print(f"\n4. Rows and storage for {PROJECTION_SONG_S:.0f} s songs at ~{BYTES_PER_ROW} B/row")
    for n_songs in PROJECTION_LIBRARIES:
        rows = {r: n_songs * PROJECTION_SONG_S * r for r in (rate, DESIGN_LANDMARKS_PER_S)}
        measured, design = rows[rate], rows[DESIGN_LANDMARKS_PER_S]
        print(
            f"   {n_songs:5d} songs: {measured / 1e6:5.2f} M rows, "
            f"{measured * BYTES_PER_ROW / 1e6:6.0f} MB (design estimate {design / 1e6:5.2f} M, "
            f"{design * BYTES_PER_ROW / 1e6:4.0f} MB)"
        )


def _report_timing() -> None:
    peaks = _analyze(0, LONG_SONG_S).peaks
    times = []
    for _ in range(TIMING_REPEATS):
        start = time.perf_counter()
        hashes, _ = generate_landmarks(peaks, CONFIG)
        times.append(time.perf_counter() - start)
    print(
        f"\n5. generate_landmarks on a {LONG_SONG_S:.0f} s song: {len(peaks)} peaks -> "
        f"{len(hashes)} landmarks in {min(times) * 1e3:.1f} ms (best of {TIMING_REPEATS})"
    )


def _draw(out: Path) -> None:
    from matplotlib.figure import Figure

    from sonic_fingerprint.visualization.plots import plot_landmarks, plot_spectrogram

    art = _analyze(RATE_SEEDS[0], FIGURE_SONG_S)
    figure = Figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    axes = figure.add_subplot()
    plot_spectrogram(art.spectrogram, ax=axes)
    plot_landmarks(
        art.spectrogram,
        art.peaks,
        art.fingerprint,
        CONFIG,
        ax=axes,
        max_landmarks=FIGURE_MAX_LANDMARKS,
    )
    axes.set_ylim(0.0, FIGURE_MAX_HZ)
    shown = min(len(art.fingerprint), FIGURE_MAX_LANDMARKS)
    axes.set_title(
        f"Synthetic song (seed {RATE_SEEDS[0]}), first {FIGURE_SONG_S:.0f} s: "
        f"{len(art.peaks)} peaks, {len(art.fingerprint)} landmarks ({shown} drawn); "
        f"fan_out {CONFIG.fan_out}, zone {CONFIG.target_dt_min_frames}-"
        f"{CONFIG.target_dt_max_frames} frames"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=FIGURE_DPI)
    print(f"\nwrote {out}: {shown} of {len(art.fingerprint)} landmarks drawn")


def main() -> int:
    """Print the hash report and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="PNG file to write")
    args = parser.parse_args()
    try:
        import matplotlib  # noqa: F401  (checked before any work is done)
    except ImportError:
        print("matplotlib is not installed: pip install -e '.[viz]'", file=sys.stderr)
        return 2

    print("Synthetic audio only: not evidence about real music (docs/08 section 6.6).\n")
    rate = _report_rate()
    _report_sharing()
    _report_library()
    _report_projection(rate)
    _report_timing()
    _draw(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
