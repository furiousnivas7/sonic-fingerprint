"""Sonic Fingerprint: an audio identification engine built on landmark fingerprinting.

The public API is the set of names re-exported here (docs/07 section 9.1): the
configuration, data types, exceptions, and ``load_audio`` (Phase 02). ``Recognizer`` and
``FingerprintGenerator`` are added by the phases that implement them.

Importing this package is cheap and never imports ``matplotlib`` or ``streamlit``
(tests T-ARCH-01 and T-ARCH-02).
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from sonic_fingerprint.audio.loader import load_audio
from sonic_fingerprint.config import (
    AudioConfig,
    EngineConfig,
    FingerprintConfig,
    LibraryConfig,
    MatchingConfig,
    load_config,
)
from sonic_fingerprint.errors import (
    AudioError,
    AudioFileNotFoundError,
    AudioTooLongError,
    AudioTooShortError,
    ConfigMismatchError,
    ConfigurationError,
    CorruptAudioError,
    DatabaseBusyError,
    DatabaseError,
    DuplicateSongError,
    EmptyAudioError,
    FingerprintError,
    InsufficientLandmarksError,
    ProcessingError,
    SchemaVersionError,
    SerializationError,
    SignalTooShortError,
    SilentAudioError,
    SongNotFoundError,
    SonicFingerprintError,
    UnsupportedFormatError,
)
from sonic_fingerprint.models import (
    AudioData,
    Fingerprint,
    MatchCandidate,
    MatchStatus,
    RecognitionResult,
    Song,
)

try:
    __version__ = version("sonic-fingerprint")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0.0.0+unknown"

__all__ = [
    "AudioConfig",
    "AudioData",
    "AudioError",
    "AudioFileNotFoundError",
    "AudioTooLongError",
    "AudioTooShortError",
    "ConfigMismatchError",
    "ConfigurationError",
    "CorruptAudioError",
    "DatabaseBusyError",
    "DatabaseError",
    "DuplicateSongError",
    "EmptyAudioError",
    "EngineConfig",
    "Fingerprint",
    "FingerprintConfig",
    "FingerprintError",
    "InsufficientLandmarksError",
    "LibraryConfig",
    "MatchCandidate",
    "MatchStatus",
    "MatchingConfig",
    "ProcessingError",
    "RecognitionResult",
    "SchemaVersionError",
    "SerializationError",
    "SignalTooShortError",
    "SilentAudioError",
    "Song",
    "SongNotFoundError",
    "SonicFingerprintError",
    "UnsupportedFormatError",
    "__version__",
    "load_audio",
    "load_config",
]
