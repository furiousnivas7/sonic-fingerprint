"""Deterministic music-like synthetic songs for tests and demos (docs/08 section 6.6).

A synthetic song is a sequence of random notes, each with a few harmonics and a decaying
envelope, over light white noise. It exercises the pipeline with content that has
music-like structure (sparse, harmonic, changing over time) without any licensing
question.

**It is not music.** Synthetic songs validate correctness and plumbing; no accuracy claim
about real recordings may be derived from them (docs/08 section 1). The generator's
settings below shape the test signal only; they are not fingerprint parameters and have
no entry in the docs/05 section 12 register.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

# ------------------------------------------------- generator design (docs/08 section 6.6)
NOTE_GAP_S = (0.1, 0.4)
"""Time from one note onset to the next, in seconds, drawn uniformly: notes overlap often."""

NOTE_LENGTH_S = (0.15, 0.6)
"""Note duration in seconds, drawn uniformly."""

MIDI_PITCH_RANGE = (45, 84)
"""Inclusive MIDI note range, drawn uniformly: A2 (110 Hz) to C6 (1 047 Hz)."""

N_HARMONICS = 4
"""Partials per note, at 1, 2, 3, 4 times the fundamental (the highest reaches 4.2 kHz)."""

HARMONIC_GAIN = (0.3, 1.0)
"""Harmonic ``h`` has amplitude ``uniform(*HARMONIC_GAIN) / h``."""

ATTACK_S = 0.005
"""Linear attack time in seconds, short enough to sound like a struck note."""

DECAY_FRACTION = 0.4
"""Exponential decay time constant, as a fraction of the note's duration."""

NOISE_DB = -40.0
"""White-noise level in dB relative to a unit-amplitude sine, added before normalising."""

PEAK_LEVEL = 0.9
"""Peak of the returned signal: headroom so that added noise or integer encoding does not clip."""

A4_HZ = 440.0
A4_MIDI = 69
SEMITONES_PER_OCTAVE = 12
_AMPLITUDE_DB_FACTOR = 20.0  # level_db = 20 * log10(amplitude)


def make_song(seed: int, duration_s: float, sample_rate: int) -> npt.NDArray[np.float32]:
    """Generate a deterministic synthetic song.

    The same ``seed`` and ``duration_s`` give the same notes at every sample rate: every
    random draw is made whether or not a harmonic fits below the Nyquist frequency.

    Args:
        seed: Seed for ``numpy.random.default_rng``; equal seeds give identical output.
        duration_s: Length in seconds; finite and greater than 0.
        sample_rate: Sampling rate in Hz, at least 1.

    Returns:
        A new mono ``float32`` array of shape ``(round(duration_s * sample_rate),)``,
        finite, with ``max|x| == PEAK_LEVEL``.

    Raises:
        ValueError: ``duration_s`` is not finite and positive, ``sample_rate`` is below 1,
            or the song would have no samples.
    """
    if not (math.isfinite(duration_s) and duration_s > 0):
        raise ValueError(f"duration_s must be finite and positive, got {duration_s}")
    if sample_rate < 1:
        raise ValueError(f"sample_rate must be at least 1, got {sample_rate}")
    n_samples = round(duration_s * sample_rate)
    if n_samples < 1:
        raise ValueError(f"{duration_s} s at {sample_rate} Hz has no samples")

    rng = np.random.default_rng(seed)
    nyquist_hz = sample_rate / 2
    song = np.zeros(n_samples, dtype=np.float64)
    onset_s = 0.0
    while onset_s < duration_s:
        length_s = rng.uniform(*NOTE_LENGTH_S)
        pitch = int(rng.integers(MIDI_PITCH_RANGE[0], MIDI_PITCH_RANGE[1] + 1))
        fundamental_hz = A4_HZ * 2.0 ** ((pitch - A4_MIDI) / SEMITONES_PER_OCTAVE)
        start = round(onset_s * sample_rate)
        stop = min(n_samples, start + round(length_s * sample_rate))
        t = np.arange(stop - start, dtype=np.float64) / sample_rate
        envelope = np.minimum(1.0, t / ATTACK_S) * np.exp(-t / (DECAY_FRACTION * length_s))
        for harmonic in range(1, N_HARMONICS + 1):
            gain = rng.uniform(*HARMONIC_GAIN) / harmonic
            phase = rng.uniform(0.0, 2.0 * np.pi)
            frequency_hz = harmonic * fundamental_hz
            if frequency_hz < nyquist_hz:
                song[start:stop] += gain * envelope * np.sin(2.0 * np.pi * frequency_hz * t + phase)
        onset_s += rng.uniform(*NOTE_GAP_S)
    song += 10.0 ** (NOISE_DB / _AMPLITUDE_DB_FACTOR) * rng.standard_normal(n_samples)
    song *= PEAK_LEVEL / np.max(np.abs(song))
    return song.astype(np.float32)
