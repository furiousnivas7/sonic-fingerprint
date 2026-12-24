"""Block-wise STFT magnitude and relative-dB spectrogram (docs/05 section 3; Phase 04).

Pure functions with no I/O. Frames start at sample positions ``k * hop_length`` and are
never padded, so only complete frames are used (docs/05 section 3.2).

**Precision.** Windowing, the FFT, and the dB conversion are computed in ``float64``; the
results are stored as ``float32`` (docs/05 sections 3.4-3.5). A ``float32`` FFT would make
the stored values depend on the NumPy version: NumPy 1.x upcasts ``float32`` input to
``complex128``, while NumPy 2.x computes in ``complex64``.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import get_window

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.errors import SignalTooShortError
from sonic_fingerprint.models import PreparedAudio, Spectrogram

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
FRAMES_PER_BLOCK = 2048
"""Frames transformed per block (docs/05 section 3.4).

Bounds the temporary memory to about 34 MB at ``n_fft = 1024`` (``float64`` frames plus
their ``complex128`` spectra). Each frame is independent, so the result does not depend
on this value. It is not a fingerprint parameter. Read at call time, so tests can vary it.
"""

AMPLITUDE_DB_FACTOR = 20.0
"""Decibels of an amplitude ratio ``r`` are ``AMPLITUDE_DB_FACTOR * log10(r)``."""

MSG_SIGNAL_TOO_SHORT = "signal has {n} samples; one STFT frame needs n_fft = {n_fft}."
"""Message of :class:`~sonic_fingerprint.errors.SignalTooShortError` (docs/05 section 3.2)."""


# --------------------------------------------------------------------- public API
def compute_stft_magnitude(
    x: npt.NDArray[np.float32], n_fft: int, hop_length: int, window: str
) -> npt.NDArray[np.float32]:
    """Compute the magnitude of the short-time Fourier transform (docs/05 sections 3.2-3.4).

    ``|X_k[b]| = |sum_n w[n] x[k*H + n] exp(-2j*pi*b*n/N)|`` with ``N = n_fft``,
    ``H = hop_length``, and the periodic window ``w``. No amplitude normalisation is
    applied: every later threshold is relative (docs/05 section 3.3).

    Frames are transformed ``FRAMES_PER_BLOCK`` at a time from a strided view, so the
    windowed frames are never all in memory at once; the result is bit-identical for any
    block size.

    Args:
        x: ``float32`` array of shape ``(L,)``, the signal. Not modified.
        n_fft: Window and FFT length ``N`` in samples, even.
        hop_length: Hop ``H`` between frame starts in samples, ``1 <= H <= N``.
        window: Window name for ``scipy.signal.get_window`` (periodic); the configuration
            allows only ``"hann"`` (docs/05 section 3.3).

    Returns:
        ``float32`` array of shape ``(n_fft // 2 + 1, n_frames)``, bins by frames, with
        ``n_frames = 1 + (L - n_fft) // hop_length``. Trailing samples that do not
        complete a frame are dropped.

    Raises:
        SignalTooShortError: ``L < n_fft``, so not even one frame fits.
    """
    n_samples = x.shape[0]
    if n_samples < n_fft:
        raise SignalTooShortError(MSG_SIGNAL_TOO_SHORT.format(n=n_samples, n_fft=n_fft))
    n_frames = 1 + (n_samples - n_fft) // hop_length
    taper: npt.NDArray[np.float64] = np.asarray(
        get_window(window, n_fft, fftbins=True), dtype=np.float64
    )
    frames = sliding_window_view(x, n_fft)[::hop_length]  # (n_frames, n_fft) view, no copy
    magnitude = np.empty((n_fft // 2 + 1, n_frames), dtype=np.float32)
    block = FRAMES_PER_BLOCK
    for start in range(0, n_frames, block):
        stop = min(start + block, n_frames)
        windowed = np.multiply(frames[start:stop], taper, dtype=np.float64)
        magnitude[:, start:stop] = np.abs(np.fft.rfft(windowed, axis=1)).T
    return magnitude


def magnitude_to_db(mag: npt.NDArray[np.float32], epsilon: float) -> npt.NDArray[np.float32]:
    """Convert magnitudes to dB relative to their own maximum (docs/05 section 3.5).

    ``S = 20 log10(mag + epsilon) - max(20 log10(mag + epsilon))``. A constant gain on the
    signal shifts every term equally, so ``S`` does not depend on playback level.

    Args:
        mag: Non-negative ``float32`` array of any shape, at least one element. Not
            modified.
        epsilon: Added before ``log10`` so that zero magnitudes stay finite
            (``FingerprintConfig.log_epsilon``).

    Returns:
        A new ``float32`` array of the same shape; its maximum is exactly ``0.0`` and every
        value is finite.
    """
    level: npt.NDArray[np.float64] = AMPLITUDE_DB_FACTOR * np.log10(
        mag.astype(np.float64) + epsilon
    )
    level -= np.max(level)  # the maximum cell becomes x - x == 0.0 exactly
    return level.astype(np.float32)


def compute_spectrogram(prepared: PreparedAudio, config: FingerprintConfig) -> Spectrogram:
    """Compute the relative-dB spectrogram of prepared audio, with its axes (docs/05 section 3).

    Args:
        prepared: Mono audio at the analysis rate.
        config: Uses ``n_fft``, ``hop_length``, ``window``, and ``log_epsilon``.

    Returns:
        The spectrogram. ``db`` is ``float32`` with shape ``(n_fft // 2 + 1, n_frames)``,
        maximum ``0.0``; ``frequencies_hz[b] = b * fs / n_fft``; ``times_s[k]`` is the
        frame centre ``(k * hop_length + n_fft / 2) / fs``. All three arrays are read-only.

    Raises:
        SignalTooShortError: ``prepared`` has fewer than ``n_fft`` samples.
    """
    magnitude = compute_stft_magnitude(
        prepared.samples, config.n_fft, config.hop_length, config.window
    )
    db = magnitude_to_db(magnitude, config.log_epsilon)
    del magnitude  # docs/04 section 11: keep only one full-size array alive
    n_bins, n_frames = db.shape
    sample_rate = prepared.sample_rate
    frequencies_hz = np.arange(n_bins, dtype=np.float64) * sample_rate / config.n_fft
    times_s = (
        np.arange(n_frames, dtype=np.float64) * config.hop_length + config.n_fft / 2
    ) / sample_rate
    for array in (db, frequencies_hz, times_s):
        array.flags.writeable = False
    log.debug("spectrogram of %s: %d bins x %d frames", prepared.source_name, n_bins, n_frames)
    return Spectrogram(
        db=db,
        frequencies_hz=frequencies_hz,
        times_s=times_s,
        sample_rate=sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
    )
