"""Mono conversion, resampling, and peak normalisation (docs/04 sections 5-8; Phase 03).

This is Stage B of the pipeline. It turns decoded :class:`~sonic_fingerprint.models.AudioData`
of any channel count and sample rate into canonical
:class:`~sonic_fingerprint.models.PreparedAudio`: mono, at ``FingerprintConfig.sample_rate``,
with its largest absolute sample equal to 1.0. It does no I/O.

Peak normalisation is *not* what makes fingerprints independent of playback level; the
relative dB thresholds downstream do that (docs/04 section 7). It keeps numeric ranges
consistent and gives the silence check a definite meaning.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, resample_poly, sosfiltfilt

from sonic_fingerprint.audio.loader import MEMORY_SOURCE_NAME
from sonic_fingerprint.config import AudioConfig, FingerprintConfig
from sonic_fingerprint.errors import SilentAudioError
from sonic_fingerprint.models import AudioData, PreparedAudio

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
HIGHPASS_ORDER = 4
"""Butterworth order of the optional high-pass (docs/04 section 8).

``sosfiltfilt`` runs the filter forwards and backwards, so the applied magnitude response
is the square of this filter's and the phase shift is zero.
"""

AMPLITUDE_DB_FACTOR = 20.0
"""Decibels of an amplitude ratio ``r`` are ``AMPLITUDE_DB_FACTOR * log10(r)``."""

# Message template, docs/04 section 9. `{threshold}` is `min_peak_amplitude` in whole dBFS.
MSG_SILENT = "{name} is silent (peak level below {threshold} dBFS)."


# --------------------------------------------------------------------- public API
def preprocess_audio(
    audio: AudioData, config: FingerprintConfig, audio_config: AudioConfig
) -> PreparedAudio:
    """Canonicalise decoded audio for analysis: mono, resample, [high-pass], peak-normalise.

    Implements docs/04 sections 5-8 in that order. ``audio`` is never modified.

    Args:
        audio: Decoded audio; ``samples`` is ``float32`` with shape
            ``(n_samples, n_channels)``.
        config: Uses ``sample_rate`` (the analysis rate, Hz) and ``highpass_hz``
            (``None`` disables the high-pass).
        audio_config: Uses ``min_peak_amplitude`` (the silence threshold, linear).

    Returns:
        The prepared audio. ``samples`` is a new read-only ``float32`` array of shape
        ``(n,)`` at ``config.sample_rate``, finite, with ``max|samples| == 1.0`` within
        ``1e-6``; ``n == ceil(n_samples * up / down)`` (docs/04 section 6).

    Raises:
        SilentAudioError: The peak after resampling (and high-pass, if enabled) is below
            ``audio_config.min_peak_amplitude``. The message names
            ``audio.metadata.source_name``.
        ValueError: ``config.highpass_hz`` is set and the resampled signal has no more
            samples than the filter's padding length (15 for the 4th-order design). Input
            from ``load_audio`` is at least ``min_duration_s`` long and never hits this.
    """
    n_channels = audio.samples.shape[1]
    mono = to_mono(audio.samples)
    resampled = resample(mono, audio.sample_rate, config.sample_rate)
    del mono  # docs/04 section 11: never keep the full-rate copy alive with the resampled one
    if config.highpass_hz is not None:
        resampled = _highpass(resampled, config.highpass_hz, config.sample_rate)
    samples, scale_factor = peak_normalize(
        resampled, audio_config.min_peak_amplitude, source_name=audio.metadata.source_name
    )
    del resampled
    samples.flags.writeable = False
    log.debug(
        "prepared %s: %d Hz x %d ch -> %d Hz mono, %d samples, scale %.4g",
        audio.metadata.source_name,
        audio.sample_rate,
        n_channels,
        config.sample_rate,
        samples.shape[0],
        scale_factor,
    )
    return PreparedAudio(
        samples=samples,
        sample_rate=config.sample_rate,
        source_sample_rate=audio.sample_rate,
        source_n_channels=n_channels,
        scale_factor=scale_factor,
        source_name=audio.metadata.source_name,
    )


def to_mono(samples: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Average the channels (docs/04 section 5).

    Args:
        samples: ``float32`` array of shape ``(n, ch)``, ``ch >= 1``.

    Returns:
        A new ``float32`` array of shape ``(n,)``, never a view of ``samples``: the single
        channel copied, or the mean of all channels.
    """
    if samples.shape[1] == 1:
        return samples[:, 0].copy()
    mono: npt.NDArray[np.float32] = samples.mean(axis=1, dtype=np.float32)
    return mono


def resample(
    x: npt.NDArray[np.float32], source_rate: int, target_rate: int
) -> npt.NDArray[np.float32]:
    """Change the sample rate by the exact rational factor ``target_rate / source_rate``.

    Implements docs/04 section 6 with ``scipy.signal.resample_poly`` and its default
    Kaiser-windowed anti-alias filter, whose delay is compensated (no time shift). The
    factor is reduced by the greatest common divisor, for example 44 100 -> 11 025 Hz is
    ``up/down = 1/4`` and 48 000 -> 11 025 Hz is ``147/640``.

    Args:
        x: ``float32`` array of shape ``(n,)``.
        source_rate: Sample rate of ``x`` in Hz, at least 1.
        target_rate: Wanted sample rate in Hz, at least 1.

    Returns:
        ``x`` itself when the rates are equal; otherwise a new ``float32`` array of shape
        ``(ceil(n * up / down),)``.
    """
    if source_rate == target_rate:
        return x
    divisor = math.gcd(target_rate, source_rate)
    up, down = target_rate // divisor, source_rate // divisor
    # docs/04 section 6: cast explicitly in case a SciPy version returns float64.
    return np.asarray(resample_poly(x, up, down), dtype=np.float32)


def peak_normalize(
    x: npt.NDArray[np.float32], min_peak: float, *, source_name: str = MEMORY_SOURCE_NAME
) -> tuple[npt.NDArray[np.float32], float]:
    """Scale ``x`` so that its largest absolute sample is 1.0 (docs/04 section 7).

    Args:
        x: ``float32`` array of shape ``(n,)``, ``n >= 1``, finite.
        min_peak: Silence threshold, linear (``AudioConfig.min_peak_amplitude``).
        source_name: File name used in the error message.

    Returns:
        ``(normalised, scale_factor)``: a new ``float32`` array of shape ``(n,)`` with
        ``max|normalised| == 1.0`` within ``1e-6``, and ``1 / max|x|``.

    Raises:
        SilentAudioError: ``max|x| < min_peak``.
    """
    peak = float(np.max(np.abs(x)))
    if peak < min_peak:
        raise SilentAudioError(
            MSG_SILENT.format(name=source_name, threshold=_format_dbfs(min_peak))
        )
    normalised: npt.NDArray[np.float32] = x / np.float32(peak)
    return normalised, 1.0 / peak


# ------------------------------------------------------------------- internals
def _highpass(
    x: npt.NDArray[np.float32], cutoff_hz: float, sample_rate: int
) -> npt.NDArray[np.float32]:
    """Apply the zero-phase Butterworth high-pass of docs/04 section 8.

    Args:
        x: ``float32`` array of shape ``(n,)``, ``n`` above the filter's padding length.
        cutoff_hz: -3 dB frequency of the single (forward) pass, in Hz.
        sample_rate: Sample rate of ``x`` in Hz.

    Returns:
        A new ``float32`` array of shape ``(n,)``. SciPy computes in ``float64``; the
        result is cast back.
    """
    sos: npt.NDArray[np.float64] = butter(
        HIGHPASS_ORDER, cutoff_hz, btype="highpass", fs=sample_rate, output="sos"
    )
    return np.asarray(sosfiltfilt(sos, x), dtype=np.float32)


def _format_dbfs(level: float) -> str:
    """Return the linear level ``0 < level <= 1`` in whole dBFS: ``1e-4`` gives minus 80.

    Negative values are written with the Unicode minus sign (U+2212), as in the docs/04
    section 9 template.
    """
    db = round(AMPLITUDE_DB_FACTOR * math.log10(level))
    return f"\N{MINUS SIGN}{-db}" if db < 0 else str(db)
