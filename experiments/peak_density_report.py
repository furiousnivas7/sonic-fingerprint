"""Phase 05 report: how peak density responds to its three controls (docs/05 section 5.3).

Run with ``python experiments/peak_density_report.py --out PATH.png``. The output path is
required, so the image never lands in the repository by accident; it is not committed
(CLAUDE.md, Git).

All input is generated in code: synthetic songs from ``evaluation.synthetic.make_song``
and seeded white noise. **These numbers describe synthetic audio only.** They show that
each control moves density in the expected direction; they are not evidence about real
music, and they are not the EXP-03 experiment that will tune the parameters.

Printed:

1. Peaks per second with the default configuration, per seed.
2. One control varied at a time, the others at their defaults: neighbourhood size,
   floor, and per-second cap, with how many one-second blocks the cap bound in.
3. Uncapped white noise against the ``1/(p*q)`` local-maximum bound.

The figure shows the peaks over the spectrogram of the first seconds of one song.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sonic_fingerprint import FingerprintConfig
from sonic_fingerprint.audio.preprocessing import peak_normalize
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import PeakSet, PreparedAudio, Spectrogram
from sonic_fingerprint.signal_processing.peaks import detect_peaks
from sonic_fingerprint.signal_processing.stft import compute_spectrogram

CONFIG = FingerprintConfig()
RATE = CONFIG.sample_rate
SEEDS = (0, 1, 2, 3, 4)
SONG_S = 30.0
NOISE_S = 60.0
NOISE_SEED = 2026
FIGURE_SONG_S = 10.0
UNCAPPED = 1_000_000  # larger than any block can hold: the cap never binds
MIN_PEAK = 1e-4  # silence threshold for peak_normalize; generated audio is never silent
FIGURE_SIZE_IN = (11.0, 5.5)
FIGURE_DPI = 120

VARIATIONS: tuple[tuple[str, dict[str, int | float]], ...] = (
    ("neighbourhood 11 x 21", {"peak_neighborhood_bins": 11, "peak_neighborhood_frames": 21}),
    ("neighbourhood 21 x 41 (default)", {}),
    ("neighbourhood 31 x 61", {"peak_neighborhood_bins": 31, "peak_neighborhood_frames": 61}),
    ("floor -30 dB", {"peak_floor_db": -30.0}),
    ("floor -50 dB (default)", {}),
    ("floor -70 dB", {"peak_floor_db": -70.0}),
    ("cap 10/s", {"max_peaks_per_second": 10}),
    ("cap 25/s (default)", {}),
    ("cap 50/s", {"max_peaks_per_second": 50}),
)


def _spectrogram(x: npt.NDArray[np.float32], name: str) -> Spectrogram:
    samples, scale = peak_normalize(x, MIN_PEAK, source_name=name)
    samples.flags.writeable = False
    prepared = PreparedAudio(
        samples=samples,
        sample_rate=RATE,
        source_sample_rate=RATE,
        source_n_channels=1,
        scale_factor=scale,
        source_name=name,
    )
    return compute_spectrogram(prepared, CONFIG)


def _duration_s(spec: Spectrogram) -> float:
    return spec.db.shape[1] * CONFIG.hop_length / RATE


def _blocks_over_cap(spec: Spectrogram, config: FingerprintConfig) -> tuple[int, int]:
    """Return how many one-second blocks hold more peaks than the cap, and the block count."""
    uncapped = detect_peaks(spec, dataclasses.replace(config, max_peaks_per_second=UNCAPPED))
    n_blocks = (spec.db.shape[1] - 1) * config.hop_length // RATE + 1
    per_block = np.bincount(
        uncapped.frames.astype(np.int64) * config.hop_length // RATE, minlength=n_blocks
    )
    return int(np.sum(per_block > config.max_peaks_per_second)), n_blocks


def _report_defaults(spectrograms: list[Spectrogram]) -> None:
    print(f"1. Default configuration, {SONG_S:.0f} s synthetic songs")
    for seed, spec in zip(SEEDS, spectrograms, strict=True):
        peaks = detect_peaks(spec, CONFIG)
        over, n_blocks = _blocks_over_cap(spec, CONFIG)
        print(
            f"   seed {seed}: {len(peaks):5d} peaks, {len(peaks) / _duration_s(spec):5.1f}/s; "
            f"cap bound in {over}/{n_blocks} blocks"
        )


def _report_variations(spectrograms: list[Spectrogram]) -> None:
    print(f"\n2. One control at a time (mean over seeds {list(SEEDS)})")
    total_s = sum(_duration_s(spec) for spec in spectrograms)
    for label, change in VARIATIONS:
        config = dataclasses.replace(CONFIG, **change)
        n_peaks = sum(len(detect_peaks(spec, config)) for spec in spectrograms)
        counts = [_blocks_over_cap(spec, config) for spec in spectrograms]
        over, n_blocks = sum(c[0] for c in counts), sum(c[1] for c in counts)
        print(
            f"   {label:33s} {n_peaks / total_s:5.1f} peaks/s; "
            f"cap bound in {over}/{n_blocks} blocks"
        )


def _report_noise() -> None:
    x = np.random.default_rng(NOISE_SEED).standard_normal(round(NOISE_S * RATE))
    spec = _spectrogram(x.astype(np.float32), "white noise")
    uncapped = detect_peaks(spec, dataclasses.replace(CONFIG, max_peaks_per_second=UNCAPPED))
    band_bins = CONFIG.max_bin - CONFIG.min_bin + 1
    area = CONFIG.peak_neighborhood_bins * CONFIG.peak_neighborhood_frames
    bound = band_bins * (RATE / CONFIG.hop_length) / area
    density = len(uncapped) / _duration_s(spec)
    print(f"\n3. White noise, {NOISE_S:.0f} s, uncapped")
    print(
        f"   {density:.2f} peaks/s; 1/(p*q) bound {bound:.2f}/s "
        f"({band_bins} bins x {RATE / CONFIG.hop_length:.2f} frames/s / {area}); "
        f"ratio {density / bound:.2f} (T-PK-09 allows up to 1.3)"
    )


def _draw(spec: Spectrogram, peaks: PeakSet, out: Path) -> None:
    from matplotlib.figure import Figure

    from sonic_fingerprint.visualization.plots import plot_peaks, plot_spectrogram

    figure = Figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    axes = figure.add_subplot()
    plot_spectrogram(spec, ax=axes)
    plot_peaks(spec, peaks, ax=axes)
    axes.set_title(
        f"Synthetic song (seed {SEEDS[0]}), first {FIGURE_SONG_S:.0f} s: {len(peaks)} peaks; "
        f"neighbourhood {CONFIG.peak_neighborhood_bins} x {CONFIG.peak_neighborhood_frames}, "
        f"floor {CONFIG.peak_floor_db:.0f} dB, cap {CONFIG.max_peaks_per_second}/s, "
        f"band {CONFIG.peak_min_hz:.0f}-{CONFIG.peak_max_hz:.0f} Hz"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=FIGURE_DPI)


def main() -> int:
    """Print the density report and draw the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="PNG file to write")
    args = parser.parse_args()
    try:
        import matplotlib  # noqa: F401  (checked before any work is done)
    except ImportError:
        print("matplotlib is not installed: pip install -e '.[viz]'", file=sys.stderr)
        return 2

    print("Synthetic audio only: not evidence about real music (docs/08 section 6.6).\n")
    spectrograms = [_spectrogram(make_song(seed, SONG_S, RATE), f"song {seed}") for seed in SEEDS]
    _report_defaults(spectrograms)
    _report_variations(spectrograms)
    _report_noise()

    short = _spectrogram(make_song(SEEDS[0], FIGURE_SONG_S, RATE), f"song {SEEDS[0]}")
    peaks = detect_peaks(short, CONFIG)
    _draw(short, peaks, args.out)
    print(f"\nwrote {args.out}: {len(peaks)} peaks over {_duration_s(short):.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
