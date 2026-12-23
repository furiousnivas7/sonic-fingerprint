"""Exception hierarchy (docs/07 section 2)."""

from __future__ import annotations

import pytest

from sonic_fingerprint import errors

# (exception, parent) exactly as in docs/07 section 2.
HIERARCHY: list[tuple[type[Exception], type[Exception]]] = [
    (errors.ConfigurationError, errors.SonicFingerprintError),
    (errors.AudioError, errors.SonicFingerprintError),
    (errors.AudioFileNotFoundError, errors.AudioError),
    (errors.EmptyAudioError, errors.AudioError),
    (errors.UnsupportedFormatError, errors.AudioError),
    (errors.CorruptAudioError, errors.AudioError),
    (errors.AudioTooShortError, errors.AudioError),
    (errors.AudioTooLongError, errors.AudioError),
    (errors.SilentAudioError, errors.AudioError),
    (errors.ProcessingError, errors.SonicFingerprintError),
    (errors.SignalTooShortError, errors.ProcessingError),
    (errors.FingerprintError, errors.SonicFingerprintError),
    (errors.InsufficientLandmarksError, errors.FingerprintError),
    (errors.SerializationError, errors.FingerprintError),
    (errors.DatabaseError, errors.SonicFingerprintError),
    (errors.DuplicateSongError, errors.DatabaseError),
    (errors.SongNotFoundError, errors.DatabaseError),
    (errors.SchemaVersionError, errors.DatabaseError),
    (errors.ConfigMismatchError, errors.DatabaseError),
    (errors.DatabaseBusyError, errors.DatabaseError),
]


@pytest.mark.parametrize(("exc", "parent"), HIERARCHY, ids=lambda x: x.__name__)
def test_exception_has_the_documented_parent(exc: type[Exception], parent: type[Exception]) -> None:
    """Each exception sits where docs/07 section 2 puts it."""
    assert exc.__bases__ == (parent,)


def test_base_error_is_the_root_of_everything_we_raise() -> None:
    """One ``except SonicFingerprintError`` catches every expected failure."""
    for exc, _ in HIERARCHY:
        assert issubclass(exc, errors.SonicFingerprintError)
    assert errors.SonicFingerprintError.__bases__ == (Exception,)


def test_audio_too_short_carries_its_attributes() -> None:
    """``AudioTooShortError`` exposes ``duration_s`` and ``minimum_s``."""
    exc = errors.AudioTooShortError("clip.wav is 0.50 s long", duration_s=0.5, minimum_s=1.0)
    assert (exc.duration_s, exc.minimum_s) == (0.5, 1.0)
    assert str(exc) == "clip.wav is 0.50 s long"


def test_audio_too_long_carries_its_attributes() -> None:
    """``AudioTooLongError`` exposes ``duration_s`` and ``maximum_s``."""
    exc = errors.AudioTooLongError("too long", duration_s=700.0, maximum_s=600.0)
    assert (exc.duration_s, exc.maximum_s) == (700.0, 600.0)


def test_insufficient_landmarks_carries_its_attributes() -> None:
    """``InsufficientLandmarksError`` exposes ``n_landmarks`` and ``minimum``."""
    exc = errors.InsufficientLandmarksError("too few", n_landmarks=12, minimum=100)
    assert (exc.n_landmarks, exc.minimum) == (12, 100)


def test_database_errors_carry_their_attributes() -> None:
    """Duplicate, not-found, and mismatch errors expose the ids the caller needs."""
    assert errors.DuplicateSongError("dup", existing_song_id=7).existing_song_id == 7
    assert errors.SongNotFoundError("missing", song_id=9).song_id == 9
    mismatch = errors.ConfigMismatchError("mismatch", db_config_id="aaaa", active_config_id="bbbb")
    assert (mismatch.db_config_id, mismatch.active_config_id) == ("aaaa", "bbbb")


def test_attribute_errors_require_their_attributes() -> None:
    """The attributes are keyword-only and mandatory, so they cannot be forgotten."""
    with pytest.raises(TypeError):
        errors.DuplicateSongError("dup")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        errors.AudioTooShortError("short", 0.5, 1.0)  # type: ignore[misc]


def test_wrapped_exceptions_keep_their_cause() -> None:
    """``raise ... from exc`` preserves the original third-party exception."""
    original = OSError("disk")
    with pytest.raises(errors.CorruptAudioError) as excinfo:
        try:
            raise original
        except OSError as exc:
            raise errors.CorruptAudioError("could not be decoded") from exc
    assert excinfo.value.__cause__ is original
