"""Exception hierarchy for Sonic Fingerprint.

Specified in docs/07 section 2. Every expected failure is a subclass of
:class:`SonicFingerprintError`. Library code raises these specific exceptions and never
returns error codes. Third-party exceptions are translated at the module boundary with
``raise ... from exc``. Message templates are in docs/04 section 9.

Exceptions that carry data (for example the offending duration) take it as keyword-only
arguments and expose it as an attribute, so callers can react without parsing messages.
"""

from __future__ import annotations


class SonicFingerprintError(Exception):
    """Base class of every exception this package raises on purpose."""


# ---------------------------------------------------------------- configuration
class ConfigurationError(SonicFingerprintError):
    """A configuration value is invalid, or a configuration key is unknown."""


# ---------------------------------------------------------------------- audio
class AudioError(SonicFingerprintError):
    """Base class of failures while reading or validating audio."""


class AudioFileNotFoundError(AudioError):
    """The audio path does not exist or is not a regular file."""


class EmptyAudioError(AudioError):
    """The audio file has zero bytes or decodes to zero samples."""


class UnsupportedFormatError(AudioError):
    """The file is not a recognised audio file, or its format is not supported."""


class CorruptAudioError(AudioError):
    """The audio file could not be decoded, or it decoded to non-finite values."""


class AudioTooShortError(AudioError):
    """The audio is shorter than ``AudioConfig.min_duration_s``.

    Attributes:
        duration_s: Actual duration in seconds.
        minimum_s: Required minimum duration in seconds.
    """

    def __init__(self, message: str, *, duration_s: float, minimum_s: float) -> None:
        """Create the error.

        Args:
            message: Human-readable message (docs/04 section 9 template).
            duration_s: Actual duration in seconds.
            minimum_s: Required minimum duration in seconds.
        """
        super().__init__(message)
        self.duration_s = duration_s
        self.minimum_s = minimum_s


class AudioTooLongError(AudioError):
    """The audio is longer than ``AudioConfig.max_duration_s``.

    Attributes:
        duration_s: Actual duration in seconds.
        maximum_s: Allowed maximum duration in seconds.
    """

    def __init__(self, message: str, *, duration_s: float, maximum_s: float) -> None:
        """Create the error.

        Args:
            message: Human-readable message (docs/04 section 9 template).
            duration_s: Actual duration in seconds.
            maximum_s: Allowed maximum duration in seconds.
        """
        super().__init__(message)
        self.duration_s = duration_s
        self.maximum_s = maximum_s


class SilentAudioError(AudioError):
    """The audio peak is below ``AudioConfig.min_peak_amplitude``."""


# ----------------------------------------------------------- signal processing
class ProcessingError(SonicFingerprintError):
    """Base class of failures in the signal-processing stages."""


class SignalTooShortError(ProcessingError):
    """The signal has fewer samples than one STFT window (``n_fft``)."""


# ----------------------------------------------------------------- fingerprint
class FingerprintError(SonicFingerprintError):
    """Base class of fingerprint failures, such as a hash field out of range."""


class InsufficientLandmarksError(FingerprintError):
    """Too few landmarks were produced to register a song.

    Attributes:
        n_landmarks: Number of landmarks produced.
        minimum: Number of landmarks required.
    """

    def __init__(self, message: str, *, n_landmarks: int, minimum: int) -> None:
        """Create the error.

        Args:
            message: Human-readable message.
            n_landmarks: Number of landmarks produced.
            minimum: Number of landmarks required.
        """
        super().__init__(message)
        self.n_landmarks = n_landmarks
        self.minimum = minimum


class SerializationError(FingerprintError):
    """A serialised fingerprint is malformed, incomplete, or of an unknown version."""


# -------------------------------------------------------------------- database
class DatabaseError(SonicFingerprintError):
    """Base class of failures in the fingerprint database."""


class DuplicateSongError(DatabaseError):
    """A song with identical audio content is already registered.

    Attributes:
        existing_song_id: Id of the song that already holds this content.
    """

    def __init__(self, message: str, *, existing_song_id: int) -> None:
        """Create the error.

        Args:
            message: Human-readable message.
            existing_song_id: Id of the song that already holds this content.
        """
        super().__init__(message)
        self.existing_song_id = existing_song_id


class SongNotFoundError(DatabaseError):
    """No song has the requested id.

    Attributes:
        song_id: The id that was not found.
    """

    def __init__(self, message: str, *, song_id: int) -> None:
        """Create the error.

        Args:
            message: Human-readable message.
            song_id: The id that was not found.
        """
        super().__init__(message)
        self.song_id = song_id


class SchemaVersionError(DatabaseError):
    """The database was created by a newer version of the software."""


class ConfigMismatchError(DatabaseError):
    """Fingerprints were produced under a different fingerprint configuration.

    Attributes:
        db_config_id: ``config_id`` stored in the database (or on the fingerprint).
        active_config_id: ``config_id`` of the configuration currently in use.
    """

    def __init__(self, message: str, *, db_config_id: str, active_config_id: str) -> None:
        """Create the error.

        Args:
            message: Human-readable message naming both ids.
            db_config_id: ``config_id`` stored in the database (or on the fingerprint).
            active_config_id: ``config_id`` of the configuration currently in use.
        """
        super().__init__(message)
        self.db_config_id = db_config_id
        self.active_config_id = active_config_id


class DatabaseBusyError(DatabaseError):
    """The database is locked by another connection and the wait timed out."""
