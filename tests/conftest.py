"""Shared test fixtures (docs/08 section 3).

Audio used by tests is generated in code; audio files are never committed (NFR-09).
The helpers are exposed as fixtures that return callables, so test modules need no
imports from this file.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from sonic_fingerprint.config import EngineConfig
from sonic_fingerprint.models import AudioData, AudioMetadata

# Default rate for generated test signals. It is the candidate analysis rate of the spec's
# worked examples (tests/candidate_config.py); the frozen default is 8000 Hz (ADR-005), so
# end-to-end tests also exercise resampling. Test signals do not depend on either value.
TEST_SAMPLE_RATE = 11025

ToneFactory = Callable[..., npt.NDArray[np.float32]]
WavWriter = Callable[..., Path]
AudioWriter = Callable[..., Path]
AudioDataFactory = Callable[..., AudioData]


def make_tone(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = TEST_SAMPLE_RATE,
    amplitude: float = 0.5,
    *,
    fade_s: float = 0.0,
) -> npt.NDArray[np.float32]:
    """Return a mono sine wave, optionally with raised-cosine fades.

    A tone that starts at full level is not band-limited at its first sample; tests that
    measure filter attenuation fade it in and out so they measure the filter, not the
    onset (docs/04 section 6).

    Args:
        freq_hz: Frequency in Hz.
        duration_s: Duration in seconds.
        sample_rate: Sampling rate in Hz.
        amplitude: Peak amplitude, linear.
        fade_s: Length of the raised-cosine fade-in and fade-out in seconds; ``0`` for
            none. At most half of ``duration_s``.

    Returns:
        ``float32`` array of shape ``(round(duration_s * sample_rate),)``.
    """
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    wave = amplitude * np.sin(2.0 * np.pi * freq_hz * t)
    n_fade = round(fade_s * sample_rate)
    if n_fade > 0:
        if 2 * n_fade > n:
            raise ValueError("fade_s must be at most half of duration_s")
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(n_fade) / n_fade)
        wave[:n_fade] *= ramp
        wave[n - n_fade :] *= ramp[::-1]
    return wave.astype(np.float32)


def make_audio_data(
    samples: npt.NDArray[np.float32],
    sample_rate: int = TEST_SAMPLE_RATE,
    *,
    source_name: str = "<memory>",
    writeable: bool = False,
) -> AudioData:
    """Wrap an in-memory array as ``AudioData``, as ``load_audio`` would return it.

    Metadata describes the array (``format="WAV"``, ``subtype="FLOAT"``, size and SHA-256
    of the raw ``float32`` bytes), so preprocessing tests need no files.

    Args:
        samples: Array of shape ``(n,)`` (mono) or ``(n, channels)``.
        sample_rate: Sampling rate in Hz.
        source_name: Value of ``metadata.source_name``.
        writeable: Leave the array writeable. ``load_audio`` returns read-only arrays;
            a writeable one lets a test detect in-place changes by comparing values.

    Returns:
        ``AudioData`` whose ``samples`` is a new 2-D ``float32`` array.
    """
    data = np.array(samples, dtype=np.float32)  # always a copy
    if data.ndim == 1:
        data = data[:, np.newaxis]
    data.flags.writeable = writeable
    n_samples, n_channels = data.shape
    metadata = AudioMetadata(
        format="WAV",
        subtype="FLOAT",
        sample_rate=sample_rate,
        n_channels=n_channels,
        n_samples=n_samples,
        duration_s=n_samples / sample_rate,
        file_size_bytes=data.nbytes,
        content_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        source_name=source_name,
    )
    return AudioData(samples=data, sample_rate=sample_rate, metadata=metadata)


def write_wav_file(
    directory: Path,
    samples: npt.NDArray[np.float32],
    sample_rate: int = TEST_SAMPLE_RATE,
    name: str = "clip.wav",
    subtype: str = "PCM_16",
) -> Path:
    """Write ``samples`` as a WAV file and return its path.

    Args:
        directory: Existing directory to write into (normally ``tmp_path``).
        samples: Array of shape ``(n,)`` or ``(n, channels)``.
        sample_rate: Sampling rate in Hz.
        name: File name.
        subtype: libsndfile subtype, for example ``"PCM_16"`` or ``"FLOAT"``.

    Returns:
        The path of the written file.
    """
    path = directory / name
    sf.write(path, samples, sample_rate, subtype=subtype)
    return path


def write_audio_file(
    directory: Path,
    samples: npt.NDArray[np.float32],
    sample_rate: int = TEST_SAMPLE_RATE,
    *,
    name: str,
    format: str,  # libsndfile's own term; mirrors soundfile.write
    subtype: str | None = None,
) -> Path:
    """Write ``samples`` in any libsndfile container and return its path.

    The container is chosen by ``format``, never by the file extension, so tests can
    write, for example, a WAV file named ``.txt``.

    Args:
        directory: Existing directory to write into (normally ``tmp_path``).
        samples: Array of shape ``(n,)`` or ``(n, channels)``.
        sample_rate: Sampling rate in Hz.
        name: File name, including any (possibly misleading) extension.
        format: libsndfile major format: ``"WAV"``, ``"WAVEX"``, ``"RF64"``, ``"FLAC"``,
            ``"OGG"``, ``"MP3"``, ``"AIFF"``, ...
        subtype: libsndfile subtype; the format's default when ``None``.

    Returns:
        The path of the written file.
    """
    path = directory / name
    sf.write(path, samples, sample_rate, format=format, subtype=subtype)
    return path


@pytest.fixture
def write_audio() -> AudioWriter:
    """Provide :func:`write_audio_file`; see its signature for the arguments."""
    return write_audio_file


@pytest.fixture
def tone() -> ToneFactory:
    """Provide :func:`make_tone`; see its signature for the arguments."""
    return make_tone


@pytest.fixture
def audio_data() -> AudioDataFactory:
    """Provide :func:`make_audio_data`; see its signature for the arguments."""
    return make_audio_data


@pytest.fixture
def write_wav() -> WavWriter:
    """Provide :func:`write_wav_file`; see its signature for the arguments."""
    return write_wav_file


@pytest.fixture
def engine_config() -> EngineConfig:
    """Provide the default engine configuration."""
    return EngineConfig()
