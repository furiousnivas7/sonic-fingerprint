"""Checks on the shared test helpers in ``conftest.py``, which every later phase relies on."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def test_tone_has_the_requested_length_dtype_and_amplitude(tone) -> None:  # type: ignore[no-untyped-def]
    """``tone`` returns float32 samples of the right length and peak."""
    x = tone(440.0, 0.5, sample_rate=8000, amplitude=0.25)
    assert x.dtype == np.float32
    assert x.shape == (4000,)
    # 440 Hz at 8 kHz does not land exactly on a sample peak, so allow a small shortfall.
    assert float(np.max(np.abs(x))) == pytest.approx(0.25, abs=1e-3)


def test_tone_energy_is_at_the_requested_frequency(tone) -> None:  # type: ignore[no-untyped-def]
    """The FFT peak of a 1 kHz tone is within one bin of 1 kHz."""
    sample_rate = 11025
    x = tone(1000.0, 1.0, sample_rate=sample_rate)
    spectrum = np.abs(np.fft.rfft(x))
    peak_hz = np.argmax(spectrum) * sample_rate / len(x)
    assert abs(peak_hz - 1000.0) <= sample_rate / len(x)


def test_tone_fade_tapers_both_ends_and_leaves_the_middle(tone) -> None:  # type: ignore[no-untyped-def]
    """``fade_s`` ramps the ends from 0 with a raised cosine; samples between are untouched."""
    plain = tone(1000.0, 1.0)
    faded = tone(1000.0, 1.0, fade_s=0.1)
    n_fade = round(0.1 * 11025)
    assert faded.dtype == np.float32
    assert faded.shape == plain.shape
    assert faded[0] == 0.0
    assert abs(float(faded[-1])) < abs(float(plain[-1])) * 1e-4
    np.testing.assert_array_equal(faded[n_fade:-n_fade], plain[n_fade:-n_fade])
    assert np.all(np.abs(faded) <= np.abs(plain))


def test_tone_rejects_a_fade_longer_than_half_the_tone(tone) -> None:  # type: ignore[no-untyped-def]
    """Fade-in and fade-out may not overlap."""
    with pytest.raises(ValueError, match="fade_s"):
        tone(1000.0, 1.0, fade_s=0.6)


def test_audio_data_wraps_mono_and_stereo_like_the_loader(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """Mono becomes ``(n, 1)``; metadata matches the array; the array is a read-only copy."""
    mono = tone(1000.0, 0.5, sample_rate=8000)
    data = audio_data(mono, 8000, source_name="m.wav")
    assert data.samples.shape == (4000, 1)
    assert data.samples.dtype == np.float32
    assert not data.samples.flags.writeable
    assert not np.shares_memory(data.samples, mono)
    meta = data.metadata
    assert (meta.sample_rate, meta.n_channels, meta.n_samples) == (8000, 1, 4000)
    assert meta.duration_s == 0.5
    assert meta.source_name == "m.wav"
    assert len(meta.content_sha256) == 64

    stereo = audio_data(np.stack([mono, mono], axis=1), 8000, writeable=True)
    assert stereo.samples.shape == (4000, 2)
    assert stereo.metadata.n_channels == 2
    assert stereo.metadata.source_name == "<memory>"
    assert stereo.samples.flags.writeable


def test_write_wav_round_trips_through_soundfile(tone, write_wav, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """A written WAV reads back with the same rate, shape, and (to PCM_16 precision) samples."""
    x = tone(440.0, 0.25, sample_rate=8000)
    path = write_wav(tmp_path, x, sample_rate=8000, name="a.wav")
    assert path == tmp_path / "a.wav"
    data, rate = sf.read(path, dtype="float32")
    assert rate == 8000
    assert data.shape == x.shape
    np.testing.assert_allclose(data, x, atol=1.0 / 2**15)  # one 16-bit quantisation step


def test_write_wav_supports_stereo(tone, write_wav, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """Stereo arrays of shape ``(n, 2)`` are written as two channels."""
    left, right = tone(440.0, 0.1), tone(880.0, 0.1)
    path = write_wav(tmp_path, np.stack([left, right], axis=1))
    assert sf.info(path).channels == 2


MP3_AVAILABLE = "MP3" in sf.available_formats()


@pytest.mark.parametrize(
    ("fmt", "subtype"),
    [
        ("WAV", "PCM_16"),
        ("WAVEX", "PCM_24"),
        ("RF64", "PCM_16"),
        ("FLAC", "PCM_16"),
        ("OGG", "VORBIS"),
        ("AIFF", "PCM_16"),
        pytest.param(
            "MP3",
            "MPEG_LAYER_III",
            marks=pytest.mark.skipif(not MP3_AVAILABLE, reason="libsndfile lacks MP3"),
        ),
    ],
)
def test_write_audio_writes_the_requested_container(  # type: ignore[no-untyped-def]
    tone, write_audio, tmp_path: Path, fmt: str, subtype: str
) -> None:
    """``write_audio`` picks the container from ``format``, whatever the extension."""
    path = write_audio(tmp_path, tone(440.0, 0.25), name="clip.bin", format=fmt, subtype=subtype)
    info = sf.info(path)
    assert (info.format, info.subtype) == (fmt, subtype)


def test_engine_config_fixture_provides_the_defaults(engine_config) -> None:  # type: ignore[no-untyped-def]
    """The ``engine_config`` fixture is the default ``EngineConfig``."""
    assert engine_config.fingerprint.config_id
