"""Tests for ``evaluation.synthetic.make_song`` (docs/08 sections 6.6 and 9.9, T-EV-14..18).

Synthetic songs are test infrastructure: these tests pin down what later phases rely on
(determinism, shape, level, and the same notes at every sample rate), not musical quality.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
import pytest
from scipy.signal import resample_poly

from sonic_fingerprint.evaluation.synthetic import (
    A4_HZ,
    A4_MIDI,
    MIDI_PITCH_RANGE,
    N_HARMONICS,
    PEAK_LEVEL,
    SEMITONES_PER_OCTAVE,
    make_song,
)
from sonic_fingerprint.signal_processing.stft import compute_stft_magnitude, magnitude_to_db

FS = 11025
HIGHEST_PARTIAL_HZ = (
    N_HARMONICS * A4_HZ * 2.0 ** ((MIDI_PITCH_RANGE[1] - A4_MIDI) / SEMITONES_PER_OCTAVE)
)  # 4th harmonic of C6, about 4 186 Hz


def _level_db(x: npt.NDArray[np.float32], n_fft: int = 512, hop: int = 128) -> npt.NDArray:
    magnitude = compute_stft_magnitude(
        np.ascontiguousarray(x, dtype=np.float32), n_fft, hop, "hann"
    )
    return magnitude_to_db(magnitude, 1e-10)


def test_same_seed_gives_identical_songs() -> None:
    """T-EV-14: equal arguments give bit-identical output; the generator has no hidden state."""
    np.testing.assert_array_equal(make_song(3, 4.0, FS), make_song(3, 4.0, FS))


def test_different_seeds_give_different_songs() -> None:
    """T-EV-14: changing the seed changes the song."""
    assert not np.array_equal(make_song(3, 4.0, FS), make_song(4, 4.0, FS))


@pytest.mark.parametrize(("duration_s", "sample_rate"), [(4.0, FS), (2.5, 8000), (0.3, 44100)])
def test_shape_dtype_finiteness_and_peak_level(duration_s: float, sample_rate: int) -> None:
    """T-EV-15: shape ``(round(duration_s * fs),)``, float32, finite, peak ``PEAK_LEVEL``."""
    song = make_song(0, duration_s, sample_rate)
    assert song.dtype == np.float32
    assert song.shape == (round(duration_s * sample_rate),)
    assert np.all(np.isfinite(song))
    assert float(np.max(np.abs(song))) == pytest.approx(PEAK_LEVEL, rel=1e-6)


def test_returns_a_new_writeable_array() -> None:
    """T-EV-15: each call returns its own array, so callers may scale or modify it."""
    first, second = make_song(0, 1.0, FS), make_song(0, 1.0, FS)
    assert first.flags.writeable
    first *= 0.5
    assert float(np.max(np.abs(second))) == pytest.approx(PEAK_LEVEL, rel=1e-6)


def test_energy_lies_in_the_note_range() -> None:
    """T-EV-18: notes dominate; almost all energy is below the highest partial."""
    song = make_song(1, 10.0, FS).astype(np.float64)
    power = np.abs(np.fft.rfft(song)) ** 2
    frequencies_hz = np.fft.rfftfreq(len(song), 1.0 / FS)
    in_range = power[frequencies_hz <= HIGHEST_PARTIAL_HZ * 1.05].sum()
    assert in_range / power.sum() > 0.99


def test_content_changes_over_time() -> None:
    """T-EV-18: many different notes: the loudest bin of each frame takes many different values."""
    level = _level_db(make_song(2, 10.0, FS), n_fft=1024, hop=256)
    assert len(np.unique(np.argmax(level, axis=0))) >= 20


def test_same_notes_at_every_sample_rate() -> None:
    """T-EV-16: the note sequence does not depend on the rate, even when harmonics do not fit.

    At 4 410 Hz the upper harmonics of notes above about 550 Hz exceed the Nyquist
    frequency and are left out. Because every random draw is made anyway, the same seed
    still yields the same notes as at 22 050 Hz, band-limited to 4 410 Hz. A generator
    that skipped those draws would diverge after the first such note (measured median
    difference above 33 dB, against 0.09 dB here).
    """
    duration_s = 8.0
    for seed in (0, 1):
        direct = make_song(seed, duration_s, 4410)
        filtered = resample_poly(make_song(seed, duration_s, 22050).astype(np.float64), 1, 5)
        a, b = _level_db(direct), _level_db(filtered.astype(np.float32))
        n_frames = min(a.shape[1], b.shape[1])
        a, b = a[:, :n_frames], b[:, :n_frames]
        loud = (a > -30.0) | (b > -30.0)
        assert float(np.median(np.abs(a - b)[loud])) < 1.0


@pytest.mark.parametrize(
    ("duration_s", "sample_rate"),
    [(0.0, FS), (-1.0, FS), (math.nan, FS), (math.inf, FS), (1.0, 0), (1e-6, FS)],
)
def test_invalid_arguments_raise_value_error(duration_s: float, sample_rate: int) -> None:
    """T-EV-17: non-positive, non-finite or sample-free durations and rates below 1 are rejected."""
    with pytest.raises(ValueError, match=r"duration_s|sample_rate|no samples"):
        make_song(0, duration_s, sample_rate)
