"""Phase 04 figure: the waveform and spectrogram of a synthetic test signal.

Run with ``python experiments/plot_spectrogram_example.py --out PATH.png``. The output path
is required, so the image never lands in the repository by accident; it is not committed
(CLAUDE.md, Git). The signal is generated in code at the analysis rate, so preprocessing
reduces to peak normalisation.

Six seconds, one feature per segment, each faded in and out over 10 ms so that segment
edges do not add clicks of their own:

====  ===========  ==================================================================
From  To           Content: what the spectrogram should show
====  ===========  ==================================================================
0.0   1.5 s        440 Hz + 1 500 Hz tones: two horizontal lines (bins 41 and 139)
1.5   3.5 s        linear chirp 100 Hz -> 5 000 Hz: a rising diagonal line
3.5   4.5 s        clicks every 0.1 s: thin vertical lines across all frequencies
4.5   5.5 s        white noise: a uniformly filled block
5.5   6.0 s        3 000 Hz tone 40 dB below full scale: a faint line
====  ===========  ==================================================================

The script prints what it checked, so the figure can be compared with expectations.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import numpy.typing as npt

from sonic_fingerprint import FingerprintConfig
from sonic_fingerprint.audio.preprocessing import peak_normalize
from sonic_fingerprint.models import PreparedAudio
from sonic_fingerprint.signal_processing.stft import compute_spectrogram

CONFIG = FingerprintConfig()
RATE = CONFIG.sample_rate
FADE_S = 0.01
SEED = 2026
FIGURE_SIZE_IN = (10.0, 7.0)
FIGURE_DPI = 120


def _faded(segment: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    n_fade = round(FADE_S * RATE)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_fade) / n_fade)
    out = segment.copy()
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _time(seconds: float) -> npt.NDArray[np.float64]:
    return np.arange(round(seconds * RATE), dtype=np.float64) / RATE


def build_signal() -> npt.NDArray[np.float32]:
    """Return the six-second test signal described in the module docstring."""
    t = _time(1.5)
    tones = 0.3 * np.sin(2 * np.pi * 440.0 * t) + 0.3 * np.sin(2 * np.pi * 1500.0 * t)
    t = _time(2.0)
    f0, f1 = 100.0, 5000.0  # linear chirp: phase = 2 pi (f0 t + (f1 - f0) t^2 / (2 T))
    chirp = 0.5 * np.sin(2 * np.pi * (f0 * t + (f1 - f0) * t**2 / (2 * 2.0)))
    clicks = np.zeros(round(1.0 * RATE))
    clicks[:: round(0.1 * RATE)] = 0.8
    noise = 0.2 * np.random.default_rng(SEED).standard_normal(round(1.0 * RATE))
    t = _time(0.5)
    quiet = 10 ** (-40 / 20) * np.sin(2 * np.pi * 3000.0 * t)
    parts = [_faded(tones), _faded(chirp), clicks, _faded(noise), _faded(quiet)]
    return np.concatenate(parts).astype(np.float32)


def main() -> int:
    """Build the signal, draw the figure, and print the checks."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="PNG file to write")
    args = parser.parse_args()
    try:
        from matplotlib.figure import Figure
    except ImportError:
        print("matplotlib is not installed: pip install -e '.[viz]'", file=sys.stderr)
        return 2
    from sonic_fingerprint.visualization.plots import plot_spectrogram, plot_waveform

    samples, scale = peak_normalize(build_signal(), 1e-4, source_name="synthetic test signal")
    samples.flags.writeable = False
    prepared = PreparedAudio(
        samples=samples,
        sample_rate=RATE,
        source_sample_rate=RATE,
        source_n_channels=1,
        scale_factor=scale,
        source_name="synthetic test signal",
    )
    spec = compute_spectrogram(prepared, CONFIG)

    figure = Figure(figsize=FIGURE_SIZE_IN, layout="constrained")
    top, bottom = figure.subplots(2, 1, sharex=True, height_ratios=(1, 2))
    plot_waveform(prepared, ax=top)
    top.set_xlabel("")  # shares the time axis of the spectrogram below
    plot_spectrogram(spec, ax=bottom)
    bottom.set_title(
        f"Spectrogram: n_fft {CONFIG.n_fft}, hop {CONFIG.hop_length}, Hann, "
        f"{CONFIG.bin_hz:.2f} Hz bins, {1000 * CONFIG.frame_seconds:.1f} ms frames"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=FIGURE_DPI)

    tone_frames = spec.times_s < 1.5 - CONFIG.n_fft / RATE
    strongest = np.argsort(spec.db[:, tone_frames].mean(axis=1))[-2:]
    print(f"wrote {args.out}")
    print(f"signal: {len(samples)} samples, {prepared.duration_s:.2f} s at {RATE} Hz")
    print(
        f"spectrogram: {spec.db.shape[0]} bins x {spec.db.shape[1]} frames, max {spec.db.max()} dB"
    )
    print(
        f"tone segment: strongest bins {sorted(strongest.tolist())} "
        f"(expected [41, 139] for 440 and 1500 Hz)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
