"""Sonic Fingerprint: an audio identification engine built on landmark fingerprinting.

The public API is the set of names re-exported here (docs/07 section 9.1): the
configuration, data types, exceptions, ``load_audio`` (Phase 02), and
``FingerprintGenerator`` (Phase 06) and ``Recognizer`` (Phase 08).

Importing this package is cheap and never imports ``matplotlib`` or ``streamlit``
(tests T-ARCH-01 and T-ARCH-02). ``FingerprintGenerator`` and ``Recognizer`` need SciPy, so
they are resolved on first access (PEP 562 module ``__getattr__``) rather than at import.
"""

from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from sonic_fingerprint.engine import Recognizer
    from sonic_fingerprint.fingerprint.generator import FingerprintGenerator

# Public names whose modules import SciPy; resolved on first access (docs/07 section 9.1).
_LAZY_EXPORTS = {
    "FingerprintGenerator": "sonic_fingerprint.fingerprint.generator",
    "Recognizer": "sonic_fingerprint.engine",
}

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
    "FingerprintGenerator",
    "InsufficientLandmarksError",
    "LibraryConfig",
    "MatchCandidate",
    "MatchStatus",
    "MatchingConfig",
    "ProcessingError",
    "RecognitionResult",
    "Recognizer",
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


def __getattr__(name: str) -> Any:
    """Import a lazily exported name on first access (PEP 562).

    Raises:
        AttributeError: ``name`` is not a public name of this package.
    """
    if name in _LAZY_EXPORTS:
        value = getattr(import_module(_LAZY_EXPORTS[name]), name)
        globals()[name] = value  # later lookups skip this function
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the public names, including those not yet imported."""
    return sorted(set(globals()) | set(_LAZY_EXPORTS))
