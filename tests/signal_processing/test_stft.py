"""Tests for ``signal_processing.stft`` (docs/08 section 9.4, T-STFT-01..13; docs/05 section 3)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from candidate_config import CANDIDATE_FINGERPRINT
from scipy.signal import get_window, stft

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.errors import SignalTooShortError
from sonic_fingerprint.models import PreparedAudio, Spectrogram
from sonic_fingerprint.signal_processing import stft as stft_module
from sonic_fingerprint.signal_processing.stft import (
    compute_spectrogram,
    compute_stft_magnitude,
    magnitude_to_db,
)

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)
N, H, FS = FP.n_fft, FP.hop_length, FP.sample_rate  # 1024, 256, 11 025 Hz
N_BINS = N // 2 + 1
GAIN_CHECK_DEPTH_DB = -60.0  # cells this far below the maximum, or nearer, are compared


def _noise(seconds: float, seed: int = 0) -> npt.NDArray[np.float32]:
    x = np.random.default_rng(seed).standard_normal(round(seconds * FS))
    return (x / np.max(np.abs(x))).astype(np.float32)


def _magnitude(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return compute_stft_magnitude(x, N, H, FP.window)


def _prepared(x: npt.NDArray[np.float32]) -> PreparedAudio:
    samples = (x / np.max(np.abs(x))).astype(np.float32)
    samples.flags.writeable = False
    return PreparedAudio(
        samples=samples,
        sample_rate=FS,
        source_sample_rate=FS,
        source_n_channels=1,
        scale_factor=1.0,
        source_name="synthetic",
    )


def _scipy_oracle(x: npt.NDArray[np.float32]) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """``scipy.signal.stft`` configured as docs/05 section 3.3 prescribes."""
    return stft(  # type: ignore[no-any-return]
        x,
        FS,
        window="hann",
        nperseg=N,
        noverlap=N - H,
        nfft=N,
        detrend=False,
        return_onesided=True,
        boundary=None,
        padded=False,
        scaling="spectrum",
    )


# ------------------------------------------------------------ frames and shape
@pytest.mark.parametrize("length", [N, N + 1, N + H - 1, N + H, N + 5 * H + 17, 3 * FS])
def test_t_stft_01_frame_count_is_one_plus_floor_of_l_minus_n_over_h(length: int) -> None:
    """T-STFT-01: ``K = 1 + (L - N) // H``; no padding."""
    assert _magnitude(np.zeros(length, dtype=np.float32)).shape[1] == 1 + (length - N) // H


def test_t_stft_02_shape_is_bins_by_frames_in_float32() -> None:
    """T-STFT-02: shape ``(N/2 + 1, K)``, dtype ``float32``."""
    mag = _magnitude(_noise(2.0))
    assert mag.shape == (N_BINS, 1 + (2 * FS - N) // H)
    assert mag.dtype == np.float32


def test_trailing_samples_that_do_not_complete_a_frame_are_ignored() -> None:
    """docs/05 section 3.2: samples after the last complete frame change nothing."""
    x = _noise(1.0)
    used = N + (1 + (len(x) - N) // H - 1) * H  # end of the last complete frame
    altered = x.copy()
    altered[used:] = 0.9
    assert used < len(x)
    np.testing.assert_array_equal(_magnitude(altered), _magnitude(x))


# ------------------------------------------------------------- spectral content
@pytest.mark.parametrize("freq_hz", [100.0, 440.0, 1000.0, 2500.0, 5000.0])
def test_t_stft_03_a_sine_peaks_at_its_nearest_bin(tone, freq_hz: float) -> None:  # type: ignore[no-untyped-def]
    """T-STFT-03: every frame of a sine at ``f`` peaks at bin ``round(f * N / fs)``."""
    mag = _magnitude(tone(freq_hz, 2.0, FS))
    assert np.all(np.argmax(mag, axis=0) == round(freq_hz * N / FS))


def test_t_stft_04_two_tones_give_two_maxima_at_their_bins(tone) -> None:  # type: ignore[no-untyped-def]
    """T-STFT-04: 440 Hz + 2 kHz -> the two largest local maxima are at bins 41 and 186."""
    frame = _magnitude(tone(440.0, 2.0, FS) + tone(2000.0, 2.0, FS))[:, 20].astype(np.float64)
    is_local_max = (frame[1:-1] > frame[:-2]) & (frame[1:-1] > frame[2:])
    maxima = np.flatnonzero(is_local_max) + 1
    top_two = maxima[np.argsort(frame[maxima])[-2:]]
    assert sorted(top_two.tolist()) == [round(440.0 * N / FS), round(2000.0 * N / FS)]


@pytest.mark.parametrize("signal", ["noise", "tone"])
def test_t_stft_05_matches_scipy_times_the_window_sum(tone, signal: str) -> None:  # type: ignore[no-untyped-def]
    """T-STFT-05: ``|X| == |scipy.signal.stft| * sum(w)`` (docs/05 section 3.3).

    SciPy divides by ``sum(w)`` (512 for this window) and computes in ``complex64`` for
    ``float32`` input; its rounding noise dominates near-zero cells, hence the absolute
    tolerance relative to the maximum.
    """
    x = _noise(10.0) if signal == "noise" else tone(1000.0, 10.0, FS)
    window_sum = float(np.sum(get_window("hann", N, fftbins=True)))
    assert window_sum == pytest.approx(N / 2)
    _, _, z = _scipy_oracle(x)
    expected = np.abs(z) * window_sum
    ours = _magnitude(x)
    assert ours.shape == expected.shape
    np.testing.assert_allclose(ours, expected, rtol=1e-4, atol=1e-6 * float(expected.max()))


def test_t_stft_06_one_frame_equals_a_naive_dft() -> None:
    """T-STFT-06: frame 17 equals the ``O(N^2)`` sum of docs/05 section 3.1."""
    x, k = _noise(1.0), 17
    n = np.arange(N)
    window = 0.5 * (1.0 - np.cos(2.0 * np.pi * n / N))  # periodic Hann, docs/05 section 3.3
    frame = x[k * H : k * H + N].astype(np.float64) * window
    bins = np.arange(N_BINS)[:, np.newaxis]
    naive = np.abs(np.sum(frame * np.exp(-2j * np.pi * bins * n / N), axis=1))
    np.testing.assert_allclose(_magnitude(x)[:, k], naive, rtol=1e-5, atol=1e-6 * naive.max())


def test_t_stft_07_an_impulse_has_a_flat_magnitude_spectrum() -> None:
    """T-STFT-07: an impulse gives ``|X[b]| = w[n0]`` in every bin of every frame it is in."""
    x = np.zeros(4 * N, dtype=np.float32)
    centre_frame = 6
    position = centre_frame * H + N // 2  # the centre of frame 6, where w == 1
    x[position] = 1.0
    mag = _magnitude(x)
    window = get_window("hann", N, fftbins=True)
    for k in range(mag.shape[1]):
        offset = position - k * H
        level = window[offset] if 0 <= offset < N else 0.0
        np.testing.assert_allclose(mag[:, k], level, rtol=1e-6, atol=1e-12)
    assert mag[:, centre_frame].min() == pytest.approx(1.0)
    assert mag[:, centre_frame + 1].max() < 1.0  # off-centre frames see a smaller w[n0]


def test_t_stft_08_shorter_than_one_window_raises() -> None:
    """T-STFT-08: ``L < N`` raises ``SignalTooShortError``; ``L == N`` gives one frame."""
    with pytest.raises(SignalTooShortError) as info:
        _magnitude(np.zeros(N - 1, dtype=np.float32))
    assert str(info.value) == f"signal has {N - 1} samples; one STFT frame needs n_fft = {N}."
    assert _magnitude(np.zeros(N, dtype=np.float32)).shape == (N_BINS, 1)


@pytest.mark.parametrize("frames_per_block", [1, 7, 2048])
def test_t_stft_09_result_is_bit_identical_for_any_block_size(
    monkeypatch: pytest.MonkeyPatch, frames_per_block: int
) -> None:
    """T-STFT-09: block sizes 1, 7, 2048 give the same bits (427 frames: not a multiple of 7)."""
    x = _noise(10.0)
    reference = _magnitude(x)
    monkeypatch.setattr(stft_module, "FRAMES_PER_BLOCK", frames_per_block)
    np.testing.assert_array_equal(_magnitude(x), reference)


def test_magnitude_and_db_are_computed_in_float64() -> None:
    """docs/05 sections 3.4-3.5: float64 maths, float32 storage, bit for bit.

    This is what makes the stored values independent of the NumPy version: a float32 FFT
    gives complex64 on NumPy 2 but complex128 on NumPy 1.
    """
    x = _noise(3.0)
    window = get_window("hann", N, fftbins=True)
    frames = np.lib.stride_tricks.sliding_window_view(x, N)[::H].astype(np.float64)
    reference = np.abs(np.fft.rfft(frames * window, axis=1)).T.astype(np.float32)
    magnitude = _magnitude(x)
    np.testing.assert_array_equal(magnitude, reference)
    level = 20.0 * np.log10(reference.astype(np.float64) + FP.log_epsilon)
    expected_db = (level - level.max()).astype(np.float32)
    np.testing.assert_array_equal(magnitude_to_db(magnitude, FP.log_epsilon), expected_db)


def test_compute_stft_magnitude_does_not_modify_its_input() -> None:
    """docs/10: inputs are never mutated."""
    x = _noise(1.0)
    before = x.copy()
    _magnitude(x)
    np.testing.assert_array_equal(x, before)


# ---------------------------------------------------------------------- dB
def _db_of(x: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    return magnitude_to_db(_magnitude(x), FP.log_epsilon)


def test_t_stft_10_db_has_maximum_zero_exactly(tone) -> None:  # type: ignore[no-untyped-def]
    """T-STFT-10: the maximum is exactly 0 dB and no cell is above it."""
    db = _db_of((0.5 * _noise(5.0) + tone(1000.0, 5.0, FS)).astype(np.float32))
    assert db.dtype == np.float32
    assert float(db.max()) == 0.0
    assert np.all(db <= 0.0)


@pytest.mark.parametrize("gain", [0.125, 4.0])
def test_t_stft_10_exact_gains_leave_every_cell_unchanged(tone, gain: float) -> None:  # type: ignore[no-untyped-def]
    """T-STFT-10: a power-of-two gain scales float32 samples exactly; every cell within 1e-4 dB."""
    x = (0.5 * _noise(5.0) + tone(1000.0, 5.0, FS)).astype(np.float32)
    np.testing.assert_allclose(_db_of(x * np.float32(gain)), _db_of(x), rtol=0, atol=1e-4)


@pytest.mark.parametrize("gain", [0.1, 3.0])
def test_t_stft_10_inexact_gains_leave_cells_above_the_rounding_floor_unchanged(  # type: ignore[no-untyped-def]
    tone, gain: float
) -> None:
    """T-STFT-10: other gains re-round every float32 sample (docs/05 section 3.5).

    That rounding noise, about 144 dB below the signal, moves only the deepest cells
    (measured: below -71.9 dB, by up to 1.2e-3 dB). Cells within 60 dB of the maximum,
    10 dB below the peak floor (P-08), stay within 1e-4 dB.
    """
    x = (0.5 * _noise(5.0) + tone(1000.0, 5.0, FS)).astype(np.float32)
    reference = _db_of(x)
    scaled = _db_of((x * np.float32(gain)).astype(np.float32))
    above = reference >= GAIN_CHECK_DEPTH_DB
    np.testing.assert_allclose(scaled[above], reference[above], rtol=0, atol=1e-4)


def test_magnitude_to_db_does_not_modify_its_input() -> None:
    """``magnitude_to_db`` returns a new array and leaves ``mag`` alone."""
    mag = _magnitude(_noise(1.0))
    before = mag.copy()
    db = magnitude_to_db(mag, FP.log_epsilon)
    np.testing.assert_array_equal(mag, before)
    assert not np.shares_memory(db, mag)


@pytest.mark.parametrize("amplitude", [0.0, 1e-12, 1e-6])
def test_t_stft_13_near_silent_input_gives_finite_db(amplitude: float) -> None:
    """T-STFT-13: no NaN/Inf. All-zero input is uniformly 0 dB (every cell is the maximum)."""
    x = (amplitude * _noise(1.0)).astype(np.float32)
    db = magnitude_to_db(_magnitude(x), FP.log_epsilon)
    assert np.isfinite(db).all()
    assert float(db.max()) == 0.0
    if amplitude == 0.0:
        assert np.all(db == 0.0)


# ------------------------------------------------------------ the Spectrogram
def test_t_stft_11_axes_are_bin_frequencies_and_frame_centre_times() -> None:
    """T-STFT-11: ``f_b = b * fs / N``; ``t_k = (k * H + N / 2) / fs``; both agree with SciPy."""
    spec = compute_spectrogram(_prepared(_noise(3.0)), FP)
    n_frames = spec.db.shape[1]
    assert spec.frequencies_hz.dtype == np.float64
    assert spec.times_s.dtype == np.float64
    np.testing.assert_array_equal(spec.frequencies_hz, np.arange(N_BINS) * FS / N)
    np.testing.assert_array_equal(spec.times_s, (np.arange(n_frames) * H + N / 2) / FS)
    f, t, _ = _scipy_oracle(_noise(3.0))
    np.testing.assert_allclose(spec.frequencies_hz, f, rtol=1e-12)
    np.testing.assert_allclose(spec.times_s, t, rtol=1e-12)
    assert spec.frequencies_hz[-1] == FS / 2


def test_compute_spectrogram_composes_magnitude_and_db() -> None:
    """``compute_spectrogram`` = ``magnitude_to_db(compute_stft_magnitude(...))`` plus metadata."""
    prepared = _prepared(_noise(2.0))
    spec = compute_spectrogram(prepared, FP)
    assert isinstance(spec, Spectrogram)
    expected = magnitude_to_db(_magnitude(prepared.samples), FP.log_epsilon)
    np.testing.assert_array_equal(spec.db, expected)
    assert (spec.sample_rate, spec.n_fft, spec.hop_length) == (FS, N, H)


def test_spectrogram_arrays_are_read_only() -> None:
    """``Spectrogram.db`` and its axes are read-only (docs/07 section 3)."""
    spec = compute_spectrogram(_prepared(_noise(1.0)), FP)
    for array in (spec.db, spec.frequencies_hz, spec.times_s):
        assert not array.flags.writeable


def test_compute_spectrogram_follows_the_configuration() -> None:
    """A non-default ``n_fft`` / ``hop_length`` changes the shape and axes accordingly."""
    config = FingerprintConfig(n_fft=512, hop_length=128)
    spec = compute_spectrogram(_prepared(_noise(1.0)), config)
    assert spec.db.shape == (257, 1 + (FS - 512) // 128)
    assert spec.frequencies_hz[1] == pytest.approx(FS / 512)
    assert spec.times_s[0] == pytest.approx(256 / FS)


def test_compute_spectrogram_rejects_audio_shorter_than_one_window() -> None:
    """``SignalTooShortError`` propagates from ``compute_spectrogram``."""
    with pytest.raises(SignalTooShortError):
        compute_spectrogram(_prepared(_noise(1.0)[: N - 1]), FP)


def test_t_stft_12_spectrogram_is_deterministic() -> None:
    """T-STFT-12: repeated calls give bit-identical spectrograms."""
    prepared = _prepared(_noise(3.0, seed=7))
    first, second = compute_spectrogram(prepared, FP), compute_spectrogram(prepared, FP)
    np.testing.assert_array_equal(first.db, second.db)
    np.testing.assert_array_equal(first.times_s, second.times_s)


def test_spectrogram_of_preprocessed_audio_keeps_a_tone_in_its_bin(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """End to end from 44.1 kHz audio: a 1 kHz tone is the 0 dB row (bin 93)."""
    from sonic_fingerprint.audio.preprocessing import preprocess_audio
    from sonic_fingerprint.config import AudioConfig

    prepared = preprocess_audio(audio_data(tone(1000.0, 3.0, 44100), 44100), FP, AudioConfig())
    spec = compute_spectrogram(prepared, FP)
    assert spec.db.shape == (N_BINS, 1 + (33075 - N) // H)
    assert np.all(np.argmax(spec.db, axis=0) == round(1000.0 * N / FS))
