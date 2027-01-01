"""Tests for ``audio.preprocessing`` (docs/08 section 9.3, T-PRE-01..16; docs/04 sections 5-8).

All signals are generated in code. Attenuation tests fade their tones in and out so that
they measure the resampling filter, not the click of a tone switching on at full level
(docs/04 section 6).
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import numpy.typing as npt
import pytest
from candidate_config import CANDIDATE_FINGERPRINT

from sonic_fingerprint.audio import preprocessing
from sonic_fingerprint.audio.preprocessing import (
    peak_normalize,
    preprocess_audio,
    resample,
    to_mono,
)
from sonic_fingerprint.config import AudioConfig
from sonic_fingerprint.errors import SilentAudioError
from sonic_fingerprint.models import PreparedAudio

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)
AUDIO = AudioConfig()
ANALYSIS_RATE = FP.sample_rate  # 11 025 Hz, the docs/04 section 6 worked rate
FROZEN_RATE = 8000  # the frozen default (ADR-005); tests/test_config.py pins it
FADE_S = 0.01  # 10 ms raised-cosine fade for attenuation measurements


def _rms(x: npt.NDArray[np.floating]) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def _db(ratio: float) -> float:
    return 20.0 * math.log10(ratio)


def _amplitude_at(x: npt.NDArray[np.floating], freq_hz: float, sample_rate: int) -> float:
    """Amplitude of the sinusoid at ``freq_hz`` in ``x``, by projection onto it."""
    t = np.arange(len(x), dtype=np.float64) / sample_rate
    return float(2.0 / len(x) * np.abs(np.sum(x * np.exp(-2j * np.pi * freq_hz * t))))


def _dominant_hz(x: npt.NDArray[np.floating], sample_rate: int, n_fft: int = FP.n_fft) -> float:
    """Frequency of the largest bin of a Hann-windowed ``n_fft`` frame from the middle of ``x``."""
    start = (len(x) - n_fft) // 2
    frame = x[start : start + n_fft].astype(np.float64) * np.hanning(n_fft)
    return float(np.argmax(np.abs(np.fft.rfft(frame))) * sample_rate / n_fft)


# ------------------------------------------------------------------ to_mono
def test_t_pre_01_stereo_to_mono_is_the_channel_mean(tone) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-01: stereo -> mono equals the channel mean; both tones survive at half level."""
    left, right = tone(1000.0, 3.0, 44100), tone(2000.0, 3.0, 44100)
    mono = to_mono(np.stack([left, right], axis=1))
    assert mono.dtype == np.float32
    assert mono.shape == (132300,)
    expected = (left.astype(np.float64) + right.astype(np.float64)) / 2.0
    np.testing.assert_allclose(mono, expected, rtol=0, atol=1e-7)
    # docs/04 section 12: "spectrum shows both tones at half amplitude" (0.5 / 2).
    assert _amplitude_at(mono, 1000.0, 44100) == pytest.approx(0.25, abs=1e-3)
    assert _amplitude_at(mono, 2000.0, 44100) == pytest.approx(0.25, abs=1e-3)


def test_t_pre_02_mono_input_keeps_its_length_and_becomes_1d(tone) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-02: ``(n, 1)`` -> ``(n,)``, same values, as a new array."""
    column = tone(1000.0, 1.0)[:, np.newaxis]
    mono = to_mono(column)
    assert mono.shape == (column.shape[0],)
    assert mono.dtype == np.float32
    np.testing.assert_array_equal(mono, column[:, 0])
    assert not np.shares_memory(mono, column)


def test_to_mono_accepts_any_channel_count(tone) -> None:  # type: ignore[no-untyped-def]
    """docs/04 section 5: any channel count >= 1 is averaged, never a view of the input."""
    channels = np.stack([tone(f, 0.5) for f in (500.0, 1000.0, 1500.0, 2000.0, 2500.0)], axis=1)
    mono = to_mono(channels)
    assert mono.shape == (channels.shape[0],)
    np.testing.assert_allclose(mono, channels.astype(np.float64).mean(axis=1), atol=1e-7)
    assert not np.shares_memory(mono, channels)


# ------------------------------------------------------------------ resample
@pytest.mark.parametrize("n", [132300, 132301, 132302, 132303, 1])
def test_t_pre_03_44100_to_11025_has_length_ceil_n_over_4(n: int) -> None:
    """T-PRE-03: 44 100 -> 11 025 Hz gives ``ceil(n / 4)`` samples."""
    out = resample(np.zeros(n, dtype=np.float32), 44100, ANALYSIS_RATE)
    assert out.shape == (math.ceil(n / 4),)


@pytest.mark.parametrize("n", [144000, 144001, 100003, 7])
def test_t_pre_04_48000_to_11025_has_length_ceil_n_147_over_640(n: int) -> None:
    """T-PRE-04: 48 000 -> 11 025 Hz gives ``ceil(n * 147 / 640)`` samples."""
    out = resample(np.zeros(n, dtype=np.float32), 48000, ANALYSIS_RATE)
    assert out.shape == (math.ceil(n * 147 / 640),)


def test_t_pre_05_equal_rates_are_the_identity(tone, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-05: equal rates return the input itself, and no filter runs."""

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("resample_poly must not run when the rates are equal")

    monkeypatch.setattr(preprocessing, "resample_poly", fail)
    x = tone(1000.0, 1.0)
    assert resample(x, ANALYSIS_RATE, ANALYSIS_RATE) is x


@pytest.mark.parametrize("source_rate", [44100, 48000, 22050, 16000, 8000])
def test_t_pre_06_a_1khz_tone_stays_at_1khz(tone, source_rate: int) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-06: after resampling, a 1 kHz tone's dominant bin is within one bin of 1 kHz."""
    out = resample(tone(1000.0, 3.0, source_rate), source_rate, ANALYSIS_RATE)
    assert abs(_dominant_hz(out, ANALYSIS_RATE) - 1000.0) <= FP.bin_hz


@pytest.mark.parametrize("n", [24000, 24001, 8003])
def test_t_pre_07_upsampling_8000_to_11025_has_the_right_length(n: int) -> None:
    """T-PRE-07: 8 000 -> 11 025 Hz (up/down = 441/320) gives ``ceil(n * 441 / 320)``."""
    out = resample(np.zeros(n, dtype=np.float32), 8000, ANALYSIS_RATE)
    assert out.shape == (math.ceil(n * 441 / 320),)


@pytest.mark.parametrize(
    ("source_rate", "up", "down"),
    [(44100, 1, 4), (22050, 1, 2), (48000, 147, 640), (16000, 441, 640), (8000, 441, 320)],
)
def test_resample_matches_the_docs_04_table(  # type: ignore[no-untyped-def]
    tone, source_rate: int, up: int, down: int
) -> None:
    """docs/04 section 6 table: the reduced factor, a 3 s length of 33 075, and float32."""
    x = tone(1000.0, 3.0, source_rate)
    out = resample(x, source_rate, ANALYSIS_RATE)
    assert out.dtype == np.float32
    assert out.shape == (math.ceil(len(x) * up / down),) == (33075,)


@pytest.mark.parametrize(
    ("source_rate", "up", "down"),
    [(44100, 80, 441), (22050, 160, 441), (48000, 1, 6), (16000, 1, 2)],
)
def test_resample_matches_the_docs_04_table_at_the_frozen_rate(  # type: ignore[no-untyped-def]
    tone, source_rate: int, up: int, down: int
) -> None:
    """docs/04 section 6 table, frozen column: 8 000 Hz, a 3 s length of 24 000, float32."""
    x = tone(1000.0, 3.0, source_rate)
    out = resample(x, source_rate, FROZEN_RATE)
    assert out.dtype == np.float32
    assert out.shape == (math.ceil(len(x) * up / down),) == (24000,)


def test_the_frozen_rate_needs_no_resampling_for_8khz_sources(tone) -> None:  # type: ignore[no-untyped-def]
    """docs/04 section 6 table: equal rates return ``x`` itself."""
    x = tone(1000.0, 3.0, FROZEN_RATE)
    assert resample(x, FROZEN_RATE, FROZEN_RATE) is x


def test_t_pre_08_an_8khz_tone_at_44100_is_attenuated_by_60_db(tone) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-08: content above the new Nyquist (5 512.5 Hz) is attenuated >= 60 dB.

    Measured over the whole output of a faded tone: 63.9 dB on scipy 1.18.1 and 1.11.1
    (docs/04 section 6).
    """
    x = tone(8000.0, 3.0, 44100, fade_s=FADE_S)
    out = resample(x, 44100, ANALYSIS_RATE)
    assert _db(_rms(out) / _rms(x)) <= -60.0


def test_upsampling_creates_no_images_of_in_band_content(tone) -> None:  # type: ignore[no-untyped-def]
    """docs/04 section 6: upsampled in-band content gains nothing above the source Nyquist.

    Content close to the source Nyquist does leak images (a documented limitation); a
    1 kHz tone at 8 kHz is far from it.
    """
    out = resample(tone(1000.0, 3.0, 8000, fade_s=FADE_S), 8000, ANALYSIS_RATE)
    power = np.abs(np.fft.rfft(out.astype(np.float64) * np.hanning(len(out)))) ** 2
    freqs = np.fft.rfftfreq(len(out), 1.0 / ANALYSIS_RATE)
    above_source_nyquist = power[freqs > 4000.0].sum() / power.sum()
    assert 10.0 * math.log10(above_source_nyquist) <= -60.0


# ------------------------------------------------------------- peak_normalize
def test_t_pre_09_normalised_peak_is_one_and_scale_factor_is_its_inverse(tone) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-09: ``max|y| == 1 +/- 1e-6`` and ``scale_factor == 1 / max|x|``."""
    x = tone(1000.0, 1.0, amplitude=0.3)
    y, scale = peak_normalize(x, AUDIO.min_peak_amplitude)
    peak = float(np.max(np.abs(x)))
    assert y.dtype == np.float32
    assert float(np.max(np.abs(y))) == pytest.approx(1.0, abs=1e-6)
    assert scale == pytest.approx(1.0 / peak, rel=1e-12)
    np.testing.assert_allclose(y, x.astype(np.float64) * scale, atol=1e-6)
    assert not np.shares_memory(y, x)


def test_t_pre_11_all_zero_input_is_silent(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-11: all-zero input raises ``SilentAudioError`` with the docs/04 section 9 message."""
    silence = audio_data(np.zeros((3 * 44100, 2), dtype=np.float32), 44100, source_name="z.wav")
    with pytest.raises(SilentAudioError) as info:
        preprocess_audio(silence, FP, AUDIO)
    assert str(info.value) == "z.wav is silent (peak level below \N{MINUS SIGN}80 dBFS)."


@pytest.mark.parametrize(("factor", "silent"), [(0.99, True), (1.0, False), (1.01, False)])
def test_t_pre_12_the_silence_threshold_is_a_strict_lower_bound(
    factor: float, silent: bool
) -> None:
    """T-PRE-12: a peak just below ``min_peak_amplitude`` raises; at or above it passes."""
    min_peak = float(np.float32(AUDIO.min_peak_amplitude))  # exactly representable in x
    x = np.array([0.0, np.float32(min_peak * factor), -0.5 * min_peak], dtype=np.float32)
    if silent:
        with pytest.raises(SilentAudioError):
            peak_normalize(x, min_peak)
    else:
        y, _ = peak_normalize(x, min_peak)
        assert float(np.max(np.abs(y))) == pytest.approx(1.0, abs=1e-6)


def test_t_pre_12_threshold_applies_through_preprocess_audio(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-12 via the pipeline: at the analysis rate nothing alters the peak first."""
    min_peak = AUDIO.min_peak_amplitude
    shape = np.sin(np.linspace(0.0, 40.0 * np.pi, ANALYSIS_RATE))
    shape /= np.max(np.abs(shape))
    quiet = audio_data((shape * min_peak * 0.99).astype(np.float32), ANALYSIS_RATE)
    loud = audio_data((shape * min_peak * 1.01).astype(np.float32), ANALYSIS_RATE)
    with pytest.raises(SilentAudioError):
        preprocess_audio(quiet, FP, AUDIO)
    assert float(np.max(np.abs(preprocess_audio(loud, FP, AUDIO).samples))) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("min_peak", "expected"),
    [(1e-3, "\N{MINUS SIGN}60"), (10 ** (-73.6 / 20), "\N{MINUS SIGN}74"), (1.0, "0")],
)
def test_silence_message_reports_the_configured_threshold(min_peak: float, expected: str) -> None:
    """docs/04 section 9: the dBFS figure is ``20 log10(min_peak_amplitude)`` in whole dB."""
    with pytest.raises(SilentAudioError) as info:
        peak_normalize(np.zeros(4, dtype=np.float32), min_peak, source_name="q.ogg")
    assert str(info.value) == f"q.ogg is silent (peak level below {expected} dBFS)."


def test_peak_normalize_names_memory_input_by_default() -> None:
    """Without ``source_name`` the message uses ``"<memory>"`` (docs/07 section 4.2)."""
    with pytest.raises(SilentAudioError, match=r"^<memory> is silent"):
        peak_normalize(np.zeros(4, dtype=np.float32), AUDIO.min_peak_amplitude)


# ----------------------------------------------------------- preprocess_audio
def test_preprocess_audio_produces_the_docs_04_vectors(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """docs/04 section 12: 3 s at 44.1 or 48 kHz -> 33 075 samples, 1 kHz kept, peak 1.0."""
    for source_rate in (44100, 48000):
        prepared = preprocess_audio(
            audio_data(tone(1000.0, 3.0, source_rate), source_rate), FP, AUDIO
        )
        assert isinstance(prepared, PreparedAudio)
        assert prepared.samples.shape == (33075,)
        assert prepared.samples.dtype == np.float32
        assert prepared.sample_rate == ANALYSIS_RATE
        assert prepared.duration_s == pytest.approx(3.0)
        assert float(np.max(np.abs(prepared.samples))) == pytest.approx(1.0, abs=1e-6)
        assert abs(_dominant_hz(prepared.samples, ANALYSIS_RATE) - 1000.0) <= FP.bin_hz


def test_prepared_samples_are_read_only(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """``PreparedAudio.samples`` is read-only (docs/07 section 3)."""
    prepared = preprocess_audio(audio_data(tone(1000.0, 1.0, 44100), 44100), FP, AUDIO)
    assert not prepared.samples.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        prepared.samples[0] = 0.0


def test_t_pre_10_gain_scaled_inputs_give_identical_prepared_audio(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-10: x and 0.1 x give the same samples (1e-6); only ``scale_factor`` differs."""
    stereo = np.stack([tone(1000.0, 3.0, 44100), tone(2500.0, 3.0, 44100)], axis=1)
    full = preprocess_audio(audio_data(stereo, 44100), FP, AUDIO)
    quiet = preprocess_audio(audio_data(stereo * np.float32(0.1), 44100), FP, AUDIO)
    np.testing.assert_allclose(quiet.samples, full.samples, rtol=0, atol=1e-6)
    assert quiet.scale_factor == pytest.approx(10.0 * full.scale_factor, rel=1e-6)
    assert (quiet.sample_rate, quiet.source_sample_rate, quiet.source_n_channels) == (
        full.sample_rate,
        full.source_sample_rate,
        full.source_n_channels,
    )


def _very_quiet(tone) -> npt.NDArray[np.float32]:  # type: ignore[no-untyped-def]
    return tone(1000.0, 3.0, 44100, amplitude=2e-4)


def _clipped(tone) -> npt.NDArray[np.float32]:  # type: ignore[no-untyped-def]
    return np.clip(tone(1000.0, 3.0, 44100, amplitude=3.0), -1.0, 1.0)


def _dc_offset(tone) -> npt.NDArray[np.float32]:  # type: ignore[no-untyped-def]
    return tone(1000.0, 3.0, 44100, amplitude=0.1) + np.float32(0.8)


@pytest.mark.parametrize("make", [_very_quiet, _clipped, _dc_offset], ids=lambda f: f.__name__)
def test_t_pre_13_no_nan_or_inf_for_awkward_inputs(tone, audio_data, make) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-13: very quiet, clipped, and DC-offset inputs give finite output with peak 1."""
    prepared = preprocess_audio(audio_data(make(tone), 44100), FP, AUDIO)
    assert np.isfinite(prepared.samples).all()
    assert float(np.max(np.abs(prepared.samples))) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("highpass_hz", [None, 100.0])
@pytest.mark.parametrize(("source_rate", "n_channels"), [(44100, 2), (11025, 1)])
def test_t_pre_14_input_audio_is_unchanged(  # type: ignore[no-untyped-def]
    tone, audio_data, highpass_hz: float | None, source_rate: int, n_channels: int
) -> None:
    """T-PRE-14: the input array keeps its values and flags, on every code path."""
    channels = np.stack([tone(1000.0 * (c + 1), 1.0, source_rate) for c in range(n_channels)], 1)
    audio = audio_data(channels, source_rate, writeable=True)
    before = audio.samples.copy()
    preprocess_audio(audio, dataclasses.replace(FP, highpass_hz=highpass_hz), AUDIO)
    np.testing.assert_array_equal(audio.samples, before)
    assert audio.samples.flags.writeable


def test_t_pre_15_source_facts_are_recorded(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-15: ``source_sample_rate``, ``source_n_channels``, ``source_name`` are kept."""
    stereo = np.stack([tone(1000.0, 2.0, 48000), tone(2000.0, 2.0, 48000)], axis=1)
    prepared = preprocess_audio(audio_data(stereo, 48000, source_name="song.flac"), FP, AUDIO)
    assert prepared.source_sample_rate == 48000
    assert prepared.source_n_channels == 2
    assert prepared.source_name == "song.flac"
    assert prepared.sample_rate == ANALYSIS_RATE


def test_t_pre_16_highpass_off_leaves_the_signal_unchanged(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-16 (off): with ``highpass_hz=None`` the output is mono -> resample -> normalise."""
    stereo = np.stack([tone(20.0, 3.0, 44100), tone(1000.0, 3.0, 44100)], axis=1)
    prepared = preprocess_audio(
        audio_data(stereo, 44100), dataclasses.replace(FP, highpass_hz=None), AUDIO
    )
    expected, _ = peak_normalize(
        resample(to_mono(stereo), 44100, ANALYSIS_RATE), AUDIO.min_peak_amplitude
    )
    np.testing.assert_array_equal(prepared.samples, expected)


def test_t_pre_16_highpass_attenuates_a_20hz_tone_by_20_db(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-PRE-16 (on): a 20 Hz tone drops >= 20 dB relative to a 1 kHz tone.

    The comparison is relative because normalisation rescales the output. 100 Hz is the
    EXP-08 candidate cut-off (docs/05 section 13).
    """
    mix = tone(20.0, 3.0, fade_s=0.2) + tone(1000.0, 3.0, fade_s=0.2)
    before = _amplitude_at(mix, 20.0, ANALYSIS_RATE) / _amplitude_at(mix, 1000.0, ANALYSIS_RATE)
    prepared = preprocess_audio(audio_data(mix), dataclasses.replace(FP, highpass_hz=100.0), AUDIO)
    after = _amplitude_at(prepared.samples, 20.0, ANALYSIS_RATE) / _amplitude_at(
        prepared.samples, 1000.0, ANALYSIS_RATE
    )
    assert _db(after / before) <= -20.0


def test_highpass_runs_before_normalisation_and_keeps_float32(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """docs/04 section 8: filtering comes first, so the final peak is still exactly 1.0."""
    mix = tone(20.0, 2.0, 44100) + tone(1000.0, 2.0, 44100)
    prepared = preprocess_audio(
        audio_data(mix, 44100), dataclasses.replace(FP, highpass_hz=100.0), AUDIO
    )
    assert prepared.samples.dtype == np.float32
    assert float(np.max(np.abs(prepared.samples))) == pytest.approx(1.0, abs=1e-6)


def test_highpass_needs_more_than_its_padding_length(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """docs/07 section 4.2: with the high-pass on, 15 analysis-rate samples are too few."""
    config = dataclasses.replace(FP, highpass_hz=100.0)
    burst = tone(1000.0, 16 / ANALYSIS_RATE)
    assert burst.shape == (16,)
    preprocess_audio(audio_data(burst), config, AUDIO)  # 16 samples: accepted
    with pytest.raises(ValueError, match="padlen"):
        preprocess_audio(audio_data(burst[:15]), config, AUDIO)


def test_silence_is_judged_after_resampling(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """The peak is measured on the resampled signal: pure out-of-band content is silent."""
    ultrasonic = tone(15000.0, 3.0, 44100, amplitude=1e-3, fade_s=FADE_S)
    with pytest.raises(SilentAudioError):
        preprocess_audio(audio_data(ultrasonic, 44100), FP, AUDIO)


def test_preprocess_audio_is_deterministic(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """docs/05 section 5.4: the same input gives bit-identical output."""
    stereo = np.stack([tone(700.0, 2.0, 48000), tone(3100.0, 2.0, 48000)], axis=1)
    first = preprocess_audio(audio_data(stereo, 48000), FP, AUDIO)
    second = preprocess_audio(audio_data(stereo, 48000), FP, AUDIO)
    np.testing.assert_array_equal(first.samples, second.samples)
    assert first.scale_factor == second.scale_factor
