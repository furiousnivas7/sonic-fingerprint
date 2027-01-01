"""Tests for ``signal_processing.peaks`` (docs/08 section 9.5, T-PK-01..13; docs/05 section 5).

Two kinds of input: spectrograms of generated signals, which exercise the real STFT
output, and hand-built spectrograms with a few cells set on a quiet background, where the
expected peaks can be stated exactly.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
import numpy.typing as npt
import pytest
from candidate_config import CANDIDATE_FINGERPRINT

from sonic_fingerprint.audio.preprocessing import preprocess_audio
from sonic_fingerprint.config import AudioConfig, FingerprintConfig
from sonic_fingerprint.errors import ConfigurationError
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import PeakSet, PreparedAudio, Spectrogram
from sonic_fingerprint.signal_processing.peaks import detect_peaks
from sonic_fingerprint.signal_processing.stft import compute_spectrogram

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)
N, H, FS = FP.n_fft, FP.hop_length, FP.sample_rate  # 1024, 256, 11 025 Hz
N_BINS = N // 2 + 1
HALF_P, HALF_Q = FP.peak_neighborhood_bins // 2, FP.peak_neighborhood_frames // 2  # 10, 20
BACKGROUND_DB = -100.0  # below any floor: hand-built background cells are never peaks
MAGNITUDE_TOLERANCE_DB = 1e-4  # gain invariance of peak levels (docs/05 section 5.5 note)

Cell = tuple[int, int]  # (frame, bin)


# ----------------------------------------------------------------------------- helpers
def _prepared(x: npt.NDArray[np.floating]) -> PreparedAudio:
    """Wrap samples as ``PreparedAudio`` as they are, without normalising them."""
    samples = np.array(x, dtype=np.float32)
    samples.flags.writeable = False
    return PreparedAudio(
        samples=samples,
        sample_rate=FS,
        source_sample_rate=FS,
        source_n_channels=1,
        scale_factor=1.0,
        source_name="synthetic",
    )


def _spec(x: npt.NDArray[np.floating]) -> Spectrogram:
    return compute_spectrogram(_prepared(x), FP)


def _hand_spec(cells: dict[Cell, float], n_frames: int, *, writeable: bool = False) -> Spectrogram:
    """A spectrogram at ``BACKGROUND_DB`` except for ``cells``, with the real axes."""
    db = np.full((N_BINS, n_frames), BACKGROUND_DB, dtype=np.float32)
    for (frame, bin_), level in cells.items():
        db[bin_, frame] = level
    db.flags.writeable = writeable
    return Spectrogram(
        db=db,
        frequencies_hz=np.arange(N_BINS, dtype=np.float64) * FS / N,
        times_s=(np.arange(n_frames, dtype=np.float64) * H + N / 2) / FS,
        sample_rate=FS,
        n_fft=N,
        hop_length=H,
    )


def _cells(peaks: PeakSet) -> list[Cell]:
    return list(zip(peaks.frames.tolist(), peaks.bins.tolist(), strict=True))


def _bin_of(freq_hz: float) -> float:
    return freq_hz * N / FS


def _near(peaks: PeakSet, freq_hz: float) -> npt.NDArray[np.bool_]:
    """Which peaks lie within one bin of ``freq_hz``."""
    return np.abs(peaks.bins - _bin_of(freq_hz)) <= 1.0


def _tone(freq_hz: float, amplitude: float, duration_s: float = 3.0) -> npt.NDArray[np.float64]:
    t = np.arange(round(duration_s * FS), dtype=np.float64) / FS
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)


def _block(frame: int) -> int:
    return frame * H // FS


# ------------------------------------------------------------------------ T-PK-01..05
def test_single_tone_gives_peaks_only_at_its_bin() -> None:
    """T-PK-01: every peak of a lone 1 kHz tone lies within one bin of 1 kHz."""
    peaks = detect_peaks(_spec(_tone(1000.0, 0.5)), FP)
    assert len(peaks) > 0
    assert np.all(_near(peaks, 1000.0))


@pytest.mark.parametrize(
    ("low_hz", "high_hz"),
    [
        (500.0, 2000.0),
        (1000.0, 1000.0 + (HALF_P + 3) * FS / N),  # just outside the 21-bin neighbourhood
    ],
)
def test_well_separated_tones_are_both_detected(low_hz: float, high_hz: float) -> None:
    """T-PK-02: tones further apart than the neighbourhood both give peaks; nothing else does."""
    peaks = detect_peaks(_spec(_tone(low_hz, 0.5) + _tone(high_hz, 0.25)), FP)
    assert np.any(_near(peaks, low_hz))
    assert np.any(_near(peaks, high_hz))
    assert np.all(_near(peaks, low_hz) | _near(peaks, high_hz))


def test_tones_within_one_neighbourhood_keep_only_the_stronger() -> None:
    """T-PK-03: a weaker tone 4.6 bins from a stronger one is suppressed."""
    peaks = detect_peaks(_spec(_tone(1000.0, 0.5) + _tone(1050.0, 0.1)), FP)
    assert len(peaks) > 0
    assert np.all(_near(peaks, 1000.0))
    assert not np.any(_near(peaks, 1050.0))


def test_neighbourhood_spans_p_bins_and_q_frames() -> None:
    """T-PK-03 (orientation): ``p`` limits the frequency extent and ``q`` the time extent.

    A cell 15 frames from a louder one (inside +/-20 frames) is suppressed; a cell 13 bins
    from it (outside +/-10 bins) is kept. Swapping ``p`` and ``q`` reverses both outcomes.
    """
    spec = _hand_spec(
        {(50, 200): 0.0, (50 + HALF_Q - 5, 200): -3.0, (50, 200 + HALF_P + 3): -3.0}, 200
    )
    assert _cells(detect_peaks(spec, FP)) == [(50, 200), (50, 200 + HALF_P + 3)]


def test_floor_is_strict() -> None:
    """T-PK-04: a cell exactly at ``peak_floor_db`` or below is excluded; just above is kept."""
    floor = FP.peak_floor_db
    spec = _hand_spec(
        {
            (50, 100): 0.0,
            (50, 300): floor + 0.01,
            (150, 400): floor,
            (150, 200): floor - 0.01,
        },
        200,
    )
    assert _cells(detect_peaks(spec, FP)) == [(50, 100), (50, 300)]


def test_quiet_tone_below_the_floor_is_excluded() -> None:
    """T-PK-04 (signals): a tone 40 dB down is kept; one 60 dB down is not."""
    x = _tone(1000.0, 0.5) + _tone(3000.0, 0.5 * 10 ** (-40 / 20)) + _tone(2000.0, 0.5 * 1e-3)
    peaks = detect_peaks(_spec(x), FP)
    assert np.any(_near(peaks, 3000.0))
    assert not np.any(_near(peaks, 2000.0))
    assert np.all(peaks.magnitudes_db > FP.peak_floor_db)


@pytest.mark.parametrize(("strong_hz", "weak_hz"), [(20.0, 100.0), (5080.0, 4980.0)])
def test_out_of_band_tone_is_excluded_and_does_not_suppress_in_band_peaks(
    strong_hz: float, weak_hz: float
) -> None:
    """T-PK-05: the band is cropped first, so a loud tone outside it hides nothing inside.

    Each strong tone is outside ``peak_min_hz .. peak_max_hz`` but within 10 bins of the
    weaker in-band tone; without the crop it would suppress it.
    """
    assert not FP.min_bin <= _bin_of(strong_hz) <= FP.max_bin
    assert abs(_bin_of(strong_hz) - _bin_of(weak_hz)) < HALF_P
    peaks = detect_peaks(_spec(_tone(strong_hz, 0.5) + _tone(weak_hz, 0.05)), FP)
    assert np.any(_near(peaks, weak_hz))
    assert np.all((peaks.bins >= FP.min_bin) & (peaks.bins <= FP.max_bin))


def test_band_crop_on_exact_cells() -> None:
    """T-PK-05 (exact): loud cells just outside the band neither appear nor suppress."""
    spec = _hand_spec(
        {
            (50, FP.min_bin - 1): 0.0,
            (50, FP.min_bin + 2): -10.0,
            (100, FP.max_bin + 1): 0.0,
            (100, FP.max_bin - 2): -10.0,
        },
        200,
    )
    assert _cells(detect_peaks(spec, FP)) == [(50, FP.min_bin + 2), (100, FP.max_bin - 2)]


# ------------------------------------------------------------------------ T-PK-06..07
def test_cap_applies_per_one_second_block_with_ties_by_frame_then_bin() -> None:
    """T-PK-06: at most ``max_peaks_per_second`` per block; equal levels go to smaller (k, b).

    Block 0 holds six peaks and keeps four: 0 dB, -2 dB, then two of the three -3 dB peaks,
    chosen by smaller frame first, then smaller bin. Block 1 holds three and keeps all,
    so the cap is not applied to the clip as a whole. Frame 43 is the last frame of block 0.
    """
    config = dataclasses.replace(
        FP, peak_neighborhood_bins=3, peak_neighborhood_frames=3, max_peaks_per_second=4
    )
    assert (_block(43), _block(44)) == (0, 1)
    spec = _hand_spec(
        {
            (30, 100): 0.0,
            (20, 150): -2.0,
            (10, 200): -3.0,
            (10, 100): -3.0,
            (5, 300): -3.0,
            (43, 250): -6.0,
            (44, 120): -10.0,
            (60, 120): -20.0,
            (80, 400): -30.0,
        },
        100,
    )
    peaks = detect_peaks(spec, config)
    assert _cells(peaks) == [
        (5, 300),
        (10, 100),
        (20, 150),
        (30, 100),
        (44, 120),
        (60, 120),
        (80, 400),
    ]


def test_flat_spectrogram_gives_at_most_the_cap_per_block_deterministically() -> None:
    """T-PK-07: in a flat spectrogram every cell ties; the cap keeps the smallest (k, b).

    Each block keeps its first frame's lowest ``max_peaks_per_second`` in-band bins.
    """
    n_frames = 130  # blocks 0, 1, 2 start at frames 0, 44, 87
    spec = _hand_spec({}, n_frames)
    flat = dataclasses.replace(spec, db=np.zeros_like(spec.db))
    cap = FP.max_peaks_per_second
    first_frames = sorted({min(k for k in range(n_frames) if _block(k) == b) for b in range(3)})
    expected = [(k, FP.min_bin + i) for k in first_frames for i in range(cap)]
    peaks = detect_peaks(flat, FP)
    assert _cells(peaks) == expected
    assert _cells(detect_peaks(flat, FP)) == expected


# ------------------------------------------------------------------------ T-PK-08..09
def test_peakset_is_sorted_unique_in_range_and_read_only() -> None:
    """T-PK-08 and docs/07 section 4.4 postconditions, on a synthetic song."""
    spec = _spec(make_song(5, 10.0, FS))
    peaks = detect_peaks(spec, FP)
    n_frames = spec.db.shape[1]

    assert len(peaks) > 0
    assert (peaks.frames.dtype, peaks.bins.dtype, peaks.magnitudes_db.dtype) == (
        np.int32,
        np.int32,
        np.float32,
    )
    keys = peaks.frames.astype(np.int64) * N_BINS + peaks.bins
    assert np.all(np.diff(keys) > 0)  # strictly increasing: sorted by (frame, bin), unique
    assert np.all((peaks.frames >= 0) & (peaks.frames < n_frames))
    assert np.all((peaks.bins >= FP.min_bin) & (peaks.bins <= FP.max_bin))
    np.testing.assert_array_equal(peaks.magnitudes_db, spec.db[peaks.bins, peaks.frames])
    assert np.all((peaks.magnitudes_db > FP.peak_floor_db) & (peaks.magnitudes_db <= 0.0))
    blocks = peaks.frames.astype(np.int64) * H // FS
    assert np.bincount(blocks).max() <= FP.max_peaks_per_second
    for array in (peaks.frames, peaks.bins, peaks.magnitudes_db):
        assert not array.flags.writeable


def test_white_noise_density_is_near_the_local_maximum_bound() -> None:
    """T-PK-09: uncapped white noise gives about ``1/(p*q)`` of the band's cells as peaks.

    docs/08 requires at most 1.3 times the bound; at least 0.7 times also guards against
    a neighbourhood larger than configured (measured: 1.02 times on 60 s).
    """
    config = dataclasses.replace(FP, max_peaks_per_second=1000)
    x = np.random.default_rng(0).standard_normal(20 * FS)
    spec = _spec(x / np.max(np.abs(x)))
    peaks = detect_peaks(spec, config)
    duration_s = spec.db.shape[1] * H / FS
    band_bins = FP.max_bin - FP.min_bin + 1
    bound_per_s = band_bins * (FS / H) / (FP.peak_neighborhood_bins * FP.peak_neighborhood_frames)
    density = len(peaks) / duration_s
    assert 0.7 * bound_per_s <= density <= 1.3 * bound_per_s


# ------------------------------------------------------------------------ T-PK-10..11
@pytest.mark.parametrize("signal", ["song", "noise"])
@pytest.mark.parametrize("gain", [0.125, 4.0, 0.1, 3.0])
def test_gain_does_not_change_the_peaks(signal: str, gain: float) -> None:
    """T-PK-10: scaling the input leaves frames and bins identical, levels within 1e-4 dB.

    Levels are relative to the spectrogram's maximum, so gain cancels up to float32
    rounding of the scaled samples (docs/05 section 3.5).
    """
    if signal == "song":
        x = make_song(11, 8.0, FS).astype(np.float64)
    else:
        x = np.random.default_rng(1).standard_normal(5 * FS)
        x /= np.max(np.abs(x))
    reference = detect_peaks(_spec(x), FP)
    scaled = detect_peaks(_spec(gain * x), FP)
    assert len(reference) > 0
    np.testing.assert_array_equal(scaled.frames, reference.frames)
    np.testing.assert_array_equal(scaled.bins, reference.bins)
    np.testing.assert_allclose(
        scaled.magnitudes_db, reference.magnitudes_db, rtol=0, atol=MAGNITUDE_TOLERANCE_DB
    )


@pytest.mark.parametrize("gain", [0.1, 3.0])
def test_gain_does_not_change_the_peaks_through_preprocessing(gain: float, audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PK-10 end to end: peak normalisation then detection give the same peaks."""
    x = make_song(12, 6.0, FS)
    reference, scaled = (
        detect_peaks(
            compute_spectrogram(preprocess_audio(audio_data(g * x), FP, AudioConfig()), FP), FP
        )
        for g in (1.0, gain)
    )
    np.testing.assert_array_equal(scaled.frames, reference.frames)
    np.testing.assert_array_equal(scaled.bins, reference.bins)
    np.testing.assert_allclose(
        scaled.magnitudes_db, reference.magnitudes_db, rtol=0, atol=MAGNITUDE_TOLERANCE_DB
    )


def test_detection_is_deterministic_and_leaves_the_input_unchanged() -> None:
    """T-PK-11: repeated calls give bit-identical results; the spectrogram is not modified."""
    spec = _spec(make_song(13, 6.0, FS))
    writeable = dataclasses.replace(spec, db=spec.db.copy())
    before = writeable.db.copy()
    first, second = detect_peaks(writeable, FP), detect_peaks(writeable, FP)
    third = detect_peaks(_spec(make_song(13, 6.0, FS)), FP)
    for result in (second, third):
        np.testing.assert_array_equal(result.frames, first.frames)
        np.testing.assert_array_equal(result.bins, first.bins)
        np.testing.assert_array_equal(result.magnitudes_db, first.magnitudes_db)
    np.testing.assert_array_equal(writeable.db, before)


# ------------------------------------------------------------------------ T-PK-12..13
def test_peaks_at_the_first_and_last_frames_and_band_edges_are_detected() -> None:
    """T-PK-12: cells outside the array count as -inf, so edges are not penalised."""
    n_frames = 200
    cells = {
        (100, 250): 0.0,
        (0, 200): -10.0,
        (n_frames - 1, 300): -10.0,
        (60, FP.min_bin): -10.0,
        (120, FP.max_bin): -10.0,
        (0, FP.min_bin): -20.0,
        (n_frames - 1, FP.max_bin): -20.0,
    }
    peaks = detect_peaks(_hand_spec(cells, n_frames), FP)
    assert _cells(peaks) == sorted(cells)


@pytest.mark.parametrize("field", ["peak_neighborhood_bins", "peak_neighborhood_frames"])
def test_even_neighbourhood_size_is_rejected(field: str) -> None:
    """T-PK-13: an even neighbourhood has no centre cell, so the configuration is refused."""
    with pytest.raises(ConfigurationError, match=field):
        FingerprintConfig(**{field: getattr(FP, field) + 1})


# ----------------------------------------------------------------------------- extras
def test_exact_plateau_cells_are_all_peaks() -> None:
    """docs/05 section 5.2: every cell of an exactly flat local maximum is a peak."""
    plateau = {(50, 200): -5.0, (50, 201): -5.0, (51, 200): -5.0, (51, 201): -5.0}
    peaks = detect_peaks(_hand_spec({(150, 400): 0.0, **plateau}, 200), FP)
    assert _cells(peaks) == [*sorted(plateau), (150, 400)]


def test_no_in_band_energy_gives_an_empty_peakset() -> None:
    """With nothing in the band above the floor the result is empty but well-typed."""
    spec = _hand_spec({(10, 0): 0.0}, 50)
    peaks = detect_peaks(spec, FP)
    assert len(peaks) == 0
    assert (peaks.frames.dtype, peaks.bins.dtype, peaks.magnitudes_db.dtype) == (
        np.int32,
        np.int32,
        np.float32,
    )
    assert peaks.to_records(spec) == []


def test_debug_log_reports_density_and_cap(caplog: pytest.LogCaptureFixture) -> None:
    """The debug line states the count, the rate, and how many blocks the cap bound."""
    config = dataclasses.replace(FP, max_peaks_per_second=1)
    spec = _hand_spec({(10, 100): 0.0, (10, 300): -5.0}, 100)
    with caplog.at_level(logging.DEBUG, logger="sonic_fingerprint.signal_processing.peaks"):
        peaks = detect_peaks(spec, config)
    assert _cells(peaks) == [(10, 100)]
    assert "peaks: 1 " in caplog.text
    assert "cap of 1/s bound in 1 block(s)" in caplog.text
