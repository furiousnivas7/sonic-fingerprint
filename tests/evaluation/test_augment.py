"""Tests for ``evaluation.augment`` (docs/08 section 7; section 9.9: T-EV-03…06, 10, 13, 19)."""

from __future__ import annotations

import math
import shutil

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.evaluation import augment
from sonic_fingerprint.evaluation.augment import (
    add_noise,
    apply_gain,
    bandpass,
    crop,
    reencode_mp3,
    reverb,
    reverb_impulse_response,
    speed_change,
)
from sonic_fingerprint.evaluation.synthetic import make_song

FS = 11025
SNR_TOLERANCE_DB = 0.1  # T-EV-03
STOP_BAND_MIN_DB = 30.0  # T-EV-06
PASS_BAND_MAX_LOSS_DB = 0.5
HAS_FFMPEG = shutil.which("ffmpeg") is not None
RT60_TOLERANCE = 0.10  # T-EV-19: decay time of the impulse response within 10 %
SCHROEDER_FIT_DB = (-5.0, -25.0)  # fit range of the backward-integrated energy decay


def _song(seed: int = 3, seconds: float = 4.0, sr: int = FS) -> npt.NDArray[np.float32]:
    return make_song(seed, seconds, sr)


def _tone(freq: float, seconds: float = 4.0, sr: int = FS) -> npt.NDArray[np.float64]:
    return np.sin(2 * np.pi * freq * np.arange(round(seconds * sr)) / sr)


def _power_db(x: npt.ArrayLike) -> float:
    return 10 * math.log10(float(np.mean(np.asarray(x, dtype=np.float64) ** 2)))


# ------------------------------------------------------------------------ T-EV-03 add_noise
@pytest.mark.parametrize("kind", ["white", "pink"])
@pytest.mark.parametrize("snr_db", [20.0, 10.0, 5.0, 0.0, -5.0])
def test_t_ev_03_measured_snr_is_within_a_tenth_of_a_db(kind: str, snr_db: float) -> None:
    x = _song()
    y = add_noise(x, snr_db, kind, np.random.default_rng(0))  # type: ignore[arg-type]
    noise = y.astype(np.float64) - x.astype(np.float64)
    assert abs(_power_db(x) - _power_db(noise) - snr_db) <= SNR_TOLERANCE_DB
    assert y.dtype == np.float32
    assert y.shape == x.shape


def test_pink_noise_falls_about_3_db_per_octave_and_white_is_flat() -> None:
    n = 1 << 18
    silence_free = np.ones(n)
    for kind, expected in (("white", 0.0), ("pink", -3.0)):
        noise = add_noise(silence_free, 0.0, kind, np.random.default_rng(1)) - 1.0  # type: ignore[arg-type]
        power = np.abs(np.fft.rfft(noise.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(n, 1 / FS)
        band = [power[(freqs >= f) & (freqs < 2 * f)].mean() for f in (250, 500, 1000, 2000)]
        slopes = np.diff(10 * np.log10(band))
        assert np.all(np.abs(slopes - expected) < 0.5), (kind, slopes)


def test_add_noise_is_reproducible_and_does_not_modify_its_input() -> None:
    x = _song()
    before = x.copy()
    first = add_noise(x, 10.0, "white", np.random.default_rng(5))
    assert np.array_equal(first, add_noise(x, 10.0, "white", np.random.default_rng(5)))
    assert not np.array_equal(first, add_noise(x, 10.0, "white", np.random.default_rng(6)))
    assert np.array_equal(x, before)


def test_infinite_snr_returns_a_copy() -> None:
    x = _song()
    y = add_noise(x, math.inf, "pink", np.random.default_rng(0))
    assert np.array_equal(y, x)
    assert y is not x


@pytest.mark.parametrize(
    ("x", "snr_db", "kind", "match"),
    [
        (np.zeros(100), 10.0, "white", "silent"),
        (np.ones(100), 10.0, "brown", "kind"),
        (np.ones(100), math.nan, "white", "snr_db"),
        (np.ones(100), -math.inf, "white", "snr_db"),
        (np.ones((10, 2)), 10.0, "white", "1-D"),
        (np.array([]), 10.0, "white", "at least one"),
        (np.array([1.0, math.inf]), 10.0, "white", "NaN or infinite"),
        (np.ones(1), 10.0, "pink", "at least one"),
    ],
)
def test_add_noise_rejects_bad_input(
    x: npt.NDArray[np.float64], snr_db: float, kind: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        add_noise(x, snr_db, kind, np.random.default_rng(0))  # type: ignore[arg-type]


# ------------------------------------------------------------------------ T-EV-04 apply_gain
@pytest.mark.parametrize("gain_db", [-30.0, -20.0, -10.0, 0.0, 6.0])
def test_t_ev_04_gain_is_exact(gain_db: float) -> None:
    x = _song()
    expected = (x.astype(np.float64) * 10 ** (gain_db / 20)).astype(np.float32)
    assert np.array_equal(apply_gain(x, gain_db), expected)


def test_t_ev_04_clipping_is_respected() -> None:
    x = _song()  # peak 0.9
    loud = apply_gain(x, 6.0, clip=True)
    assert float(np.max(np.abs(loud))) == 1.0
    assert np.any(np.abs(x.astype(np.float64) * 10 ** (6 / 20)) > 1.0)
    unclipped = apply_gain(x, 6.0)
    assert float(np.max(np.abs(unclipped))) > 1.0
    inside = np.abs(unclipped) <= 1.0
    assert np.array_equal(loud[inside], unclipped[inside])


def test_apply_gain_rejects_non_finite_gain() -> None:
    with pytest.raises(ValueError, match="gain_db"):
        apply_gain(np.ones(4), math.inf)


# ------------------------------------------------------------------------ T-EV-05 crop
@pytest.mark.parametrize("length_s", [10.0, 5.0, 3.0, 2.0, 0.5, 1 / FS])
def test_t_ev_05_crop_has_the_exact_length(length_s: float) -> None:
    x = _song(seconds=12.0)
    y = crop(x, FS, 100, length_s)
    assert y.size == round(length_s * FS)
    assert np.array_equal(y, x[100 : 100 + y.size])


def test_t_ev_05_seeded_starts_reproduce_the_same_excerpts() -> None:
    x = _song(seconds=12.0)
    n = round(5.0 * FS)

    def excerpts(seed: int) -> list[npt.NDArray[np.float32]]:
        rng = np.random.default_rng(seed)
        return [crop(x, FS, int(rng.integers(0, x.size - n + 1)), 5.0) for _ in range(5)]

    assert all(np.array_equal(a, b) for a, b in zip(excerpts(9), excerpts(9), strict=True))
    assert not all(np.array_equal(a, b) for a, b in zip(excerpts(9), excerpts(10), strict=True))


@pytest.mark.parametrize(
    ("start", "length_s"),
    [(-1, 1.0), (0, 0.0), (0, 1e-6), (0, 5.0), (4 * FS, 0.1), (0, math.nan)],
)
def test_crop_rejects_excerpts_outside_the_signal(start: int, length_s: float) -> None:
    with pytest.raises(ValueError, match="cannot take"):
        crop(np.ones(4 * FS), FS, start, length_s)


def test_crop_may_end_exactly_at_the_last_sample() -> None:
    x = np.arange(100, dtype=np.float32)
    assert np.array_equal(crop(x, 10, 90, 1.0), x[90:])
    with pytest.raises(ValueError, match="cannot take"):
        crop(x, 10, 91, 1.0)


def test_crop_rejects_a_bad_sample_rate() -> None:
    with pytest.raises(ValueError, match="sr"):
        crop(np.ones(10), 0, 0, 0.1)


# ------------------------------------------------------------------------ T-EV-06 bandpass
@pytest.mark.parametrize(
    ("sr", "low", "high"),
    [(11025, 300.0, 3400.0), (11025, 300.0, 1000.0), (44100, 300.0, 3400.0)],
)
def test_t_ev_06_stop_band_one_octave_out_is_attenuated_30_db(
    sr: int, low: float, high: float
) -> None:
    middle = slice(sr, 3 * sr)  # away from the filter's edge transients
    outside = [low / 2] + ([2 * high] if 2 * high < sr / 2 else [])
    for freq in outside:
        x = _tone(freq, sr=sr)
        loss = _power_db(x[middle]) - _power_db(bandpass(x, sr, low, high)[middle])
        assert loss >= STOP_BAND_MIN_DB, (freq, loss)
    centre = math.sqrt(low * high)
    x = _tone(centre, sr=sr)
    loss = _power_db(x[middle]) - _power_db(bandpass(x, sr, low, high)[middle])
    assert abs(loss) <= PASS_BAND_MAX_LOSS_DB


def test_bandpass_returns_a_new_float32_array_of_the_same_length() -> None:
    x = _song()
    before = x.copy()
    y = bandpass(x, FS, 300.0, 3400.0)
    assert (y.dtype, y.shape) == (np.float32, x.shape)
    assert np.array_equal(x, before)


@pytest.mark.parametrize(("low", "high"), [(0.0, 1000.0), (1000.0, 1000.0), (300.0, FS / 2)])
def test_bandpass_rejects_a_bad_band(low: float, high: float) -> None:
    with pytest.raises(ValueError, match="low_hz < high_hz"):
        bandpass(np.ones(FS), FS, low, high)


# ------------------------------------------------------------------------ T-EV-10 reencode_mp3
@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg is not installed")
@pytest.mark.parametrize("bitrate_kbps", [128, 64])
def test_t_ev_10_reencode_mp3_runs(bitrate_kbps: int) -> None:
    sr = 44100
    x = _song(seconds=3.0, sr=sr)
    y = reencode_mp3(x, sr, bitrate_kbps)
    assert y.dtype == np.float32
    assert np.all(np.isfinite(y))
    assert abs(y.size - x.size) <= 2 * 1152  # at most two MP3 frames of delay or padding
    assert abs(_power_db(y) - _power_db(x)) < 1.0
    assert not np.array_equal(y[: x.size], x[: y.size])  # the codec changed something


@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg is not installed")
def test_reencode_mp3_honours_the_bitrate_at_44_1_khz() -> None:
    sr = 44100
    x = _song(seconds=3.0, sr=sr)
    high, low = reencode_mp3(x, sr, 128), reencode_mp3(x, sr, 64)
    n = min(x.size, high.size, low.size)

    def error_db(y: npt.NDArray[np.float32]) -> float:
        return _power_db(y[:n].astype(np.float64) - x[:n])

    assert error_db(low) > error_db(high)  # fewer bits, more coding error


@pytest.mark.ffmpeg
@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg is not installed")
def test_reencode_mp3_reports_an_ffmpeg_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    real = augment._ffmpeg

    def broken(arguments: list[str], step: str) -> bytes:
        return real([*arguments[:-1], "-codec:a", "no-such-codec", arguments[-1]], step)

    monkeypatch.setattr(augment, "_ffmpeg", broken)
    with pytest.raises(RuntimeError, match="ffmpeg failed \\(encode"):
        reencode_mp3(_song(seconds=1.0), FS, 64)


def test_reencode_mp3_without_ffmpeg_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(augment.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="ffmpeg"):
        reencode_mp3(_song(seconds=1.0), FS, 64)


@pytest.mark.parametrize("bitrate", [0, -64, 64.0, True])
def test_reencode_mp3_rejects_a_bad_bitrate(bitrate: object) -> None:
    with pytest.raises(ValueError, match="bitrate_kbps"):
        reencode_mp3(np.ones(10), FS, bitrate)  # type: ignore[arg-type]


# ------------------------------------------------------------------------ T-EV-19 reverb
def _measured_rt60(response: npt.NDArray[np.float64], sr: int) -> float:
    """RT60 from Schroeder backward integration, fitted from -5 to -25 dB (T20 x 3)."""
    energy = np.cumsum((response**2)[::-1])[::-1]
    level = 10 * np.log10(energy / energy[0])
    start = int(np.argmax(level <= SCHROEDER_FIT_DB[0]))
    stop = int(np.argmax(level <= SCHROEDER_FIT_DB[1]))
    seconds = np.arange(response.size) / sr
    slope = np.polyfit(seconds[start:stop], level[start:stop], 1)[0]
    return float(-60.0 / slope)


@pytest.mark.parametrize("sr", [FS, 44100])
@pytest.mark.parametrize("rt60_s", [0.3, 0.6])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_t_ev_19_impulse_response_decays_60_db_in_rt60(sr: int, rt60_s: float, seed: int) -> None:
    response = reverb_impulse_response(sr, rt60_s, np.random.default_rng(seed))
    assert response.shape == (round(rt60_s * sr),)
    assert math.isclose(float(np.sum(response**2)), 1.0, rel_tol=1e-12)
    assert abs(_measured_rt60(response, sr) - rt60_s) <= RT60_TOLERANCE * rt60_s


def test_reverb_keeps_length_and_roughly_the_power() -> None:
    x = _song()
    y = reverb(x, FS, 0.6, np.random.default_rng(1))
    assert y.dtype == np.float32
    assert y.shape == x.shape
    assert abs(_power_db(y) - _power_db(x)) < 3.0
    assert not np.allclose(y, x)


def test_reverb_is_reproducible_and_leaves_the_input_alone() -> None:
    x = _song()
    before = x.copy()
    first = reverb(x, FS, 0.3, np.random.default_rng(7))
    second = reverb(x, FS, 0.3, np.random.default_rng(7))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(x, before)


def test_reverb_smears_an_impulse_forwards_only() -> None:
    x = np.zeros(FS)
    x[100] = 1.0
    y = reverb(x, FS, 0.3, np.random.default_rng(0))
    assert np.max(np.abs(y[:100])) < 1e-12  # FFT convolution leaves only rounding noise
    assert np.count_nonzero(y[100:]) > 0.3 * FS * 0.9


@pytest.mark.parametrize("rt60_s", [0.0, -0.1, math.nan, math.inf, 1e-6])
def test_reverb_rejects_bad_rt60(rt60_s: float) -> None:
    with pytest.raises(ValueError, match="rt60_s"):
        reverb(_song(), FS, rt60_s, np.random.default_rng(0))


# ------------------------------------------------------------------------ T-EV-13 speed_change
@pytest.mark.parametrize("factor", [0.95, 0.98, 0.99, 1.0, 1.01, 1.02, 1.05])
def test_t_ev_13_length_scales_by_one_over_factor(factor: float) -> None:
    x = _song(seconds=5.0)
    y = speed_change(x, factor)
    assert y.dtype == np.float32
    assert y.shape == (math.ceil(x.size / factor),)


@pytest.mark.parametrize("factor", [0.95, 1.02, 1.05])
def test_speed_change_moves_the_pitch_by_the_factor(factor: float) -> None:
    y = speed_change(_tone(1000.0, seconds=2.0), factor)
    spectrum = np.abs(np.fft.rfft(y))
    peak_hz = np.argmax(spectrum) * FS / y.size
    assert abs(peak_hz - 1000.0 * factor) <= FS / y.size


def test_speed_change_of_one_is_a_copy() -> None:
    x = _song()
    y = speed_change(x, 1.0)
    np.testing.assert_array_equal(y, x)
    assert y is not x


@pytest.mark.parametrize("factor", [0.0, -1.0, math.nan, math.inf, True])
def test_speed_change_rejects_bad_factors(factor: float) -> None:
    with pytest.raises(ValueError, match="factor"):
        speed_change(_song(), factor)


def test_speed_change_rejects_a_factor_too_small_to_represent() -> None:
    with pytest.raises(ValueError, match="factor"):
        speed_change(_song(), 1e-4)
