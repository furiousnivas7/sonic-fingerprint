"""Shared test fixtures (docs/08 section 3).

Audio used by tests is generated in code; audio files are never committed (NFR-09).
The helpers are exposed as fixtures that return callables, so test modules need no
imports from this file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from sonic_fingerprint.config import EngineConfig

# Default analysis rate for generated test signals; equals FingerprintConfig.sample_rate
# at the time of writing, but test signals do not depend on it staying so.
TEST_SAMPLE_RATE = 11025

ToneFactory = Callable[..., npt.NDArray[np.float32]]
WavWriter = Callable[..., Path]
AudioWriter = Callable[..., Path]


def make_tone(
    freq_hz: float,
    duration_s: float,
    sample_rate: int = TEST_SAMPLE_RATE,
    amplitude: float = 0.5,
) -> npt.NDArray[np.float32]:
    """Return a mono sine wave.

    Args:
        freq_hz: Frequency in Hz.
        duration_s: Duration in seconds.
        sample_rate: Sampling rate in Hz.
        amplitude: Peak amplitude, linear.

    Returns:
        ``float32`` array of shape ``(round(duration_s * sample_rate),)``.
    """
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / sample_rate
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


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
    """Provide :func:`make_tone`: ``tone(freq_hz, duration_s, sample_rate, amplitude)``."""
    return make_tone


@pytest.fixture
def write_wav() -> WavWriter:
    """Provide :func:`write_wav_file`; see its signature for the arguments."""
    return write_wav_file


@pytest.fixture
def engine_config() -> EngineConfig:
    """Provide the default engine configuration."""
    return EngineConfig()
