"""``Recognizer``: the UI-independent entry point (docs/07 section 9; docs/02 section 3).

Wires the loader, the fingerprint generator, the repository and the matcher together.
The command line and, from Phase 11, the dashboard use only this facade. The recognition
log (``identify(..., log=True)``) needs schema v2 and arrives in Phase 11.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import time
from pathlib import Path
from typing import BinaryIO, Literal

from sonic_fingerprint.audio.loader import load_audio
from sonic_fingerprint.config import EngineConfig, load_config
from sonic_fingerprint.database.repository import FingerprintRepository
from sonic_fingerprint.errors import DuplicateSongError, InsufficientLandmarksError
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.matching.matcher import SongMatcher
from sonic_fingerprint.models import (
    AnalysisArtifacts,
    AudioData,
    IntegrityReport,
    LibraryStats,
    RecognitionResult,
    Song,
)

log = logging.getLogger(__name__)

_MS_PER_S = 1000.0

Source = str | os.PathLike[str] | BinaryIO
OnDuplicatePolicy = Literal["error", "skip"]

MSG_DUPLICATE = "this audio is already registered as song id {song_id} ({title!r})"
MSG_TOO_FEW_LANDMARKS = (
    "{name} gives {n} landmarks; at least {minimum} are needed to register a song "
    "(library.min_reference_landmarks)"
)


def _file_path(source: Source) -> str | None:
    """Return the absolute path of a path source, or ``None`` for a file object."""
    if isinstance(source, str | os.PathLike):
        return str(Path(source).resolve())
    return None


class Recognizer:
    """Register reference songs and identify clips (docs/07 section 9).

    Args:
        repository: An open library; the recognizer closes it in :meth:`close`.
        config: The engine configuration. Its fingerprint section must be the library's
            (``FingerprintRepository.open`` checks this).
    """

    def __init__(self, repository: FingerprintRepository, config: EngineConfig) -> None:
        """Build the generator and the matcher around ``repository``."""
        self._repository = repository
        self._config = config
        self._generator = FingerprintGenerator(config.fingerprint, config.audio)
        self._matcher = SongMatcher(repository, repository, config.matching, config.fingerprint)

    @classmethod
    def open(
        cls, config: EngineConfig | None = None, *, db_path: str | os.PathLike[str] | None = None
    ) -> Recognizer:
        """Resolve the configuration and open (or create) the library.

        Args:
            config: The configuration. ``None`` resolves it with ``load_config()``:
                environment (``SONIC_FP_DB``), then defaults (docs/03 section 7.3).
            db_path: Library file; overrides ``config.library.db_path``.

        Returns:
            The recognizer.

        Raises:
            ConfigurationError: The configuration is invalid.
            ConfigMismatchError: The library was built with another fingerprint configuration.
            SchemaVersionError: The library was written by a newer version.
            DatabaseError: The file cannot be opened or is not a library.
        """
        resolved = load_config() if config is None else config
        if db_path is not None:
            library = dataclasses.replace(resolved.library, db_path=os.fspath(db_path))
            resolved = dataclasses.replace(resolved, library=library)
        repository = FingerprintRepository.open(
            resolved.library.db_path, resolved.fingerprint, resolved.library
        )
        return cls(repository, resolved)

    @property
    def config(self) -> EngineConfig:
        """The active configuration."""
        return self._config

    # ---------------------------------------------------------------- registration
    def register_song(
        self,
        source: Source,
        *,
        title: str,
        artist: str = "",
        on_duplicate: OnDuplicatePolicy | None = None,
    ) -> Song:
        """Load, fingerprint, and store a reference song (docs/02 section 3.1).

        Args:
            source: Audio file path or seekable binary file object.
            title: Song title; must not be blank.
            artist: Artist name; may be empty.
            on_duplicate: What to do when identical audio is already registered:
                ``"error"`` raises, ``"skip"`` returns the existing song and writes nothing.
                ``None`` uses ``config.library.on_duplicate``.

        Returns:
            The stored song (or, with ``"skip"``, the existing one).

        Raises:
            AudioError: The audio cannot be loaded (any subclass).
            ProcessingError: The prepared audio is shorter than one analysis frame.
            DuplicateSongError: Identical audio is registered and the policy is ``"error"``.
            InsufficientLandmarksError: Fewer than ``min_reference_landmarks`` landmarks.
            DatabaseError: The write failed; nothing was stored.
        """
        policy = self._config.library.on_duplicate if on_duplicate is None else on_duplicate
        audio = load_audio(source, self._config.audio)
        existing = self._repository.find_by_sha256(audio.metadata.content_sha256)
        if existing is not None:
            if policy == "skip":
                log.info("skipped %r: already registered as song %d", title, existing.id)
                return existing
            raise DuplicateSongError(
                MSG_DUPLICATE.format(song_id=existing.id, title=existing.title),
                existing_song_id=existing.id,
            )
        fingerprint = self._generator.generate(audio)
        minimum = self._config.library.min_reference_landmarks
        if len(fingerprint) < minimum:
            raise InsufficientLandmarksError(
                MSG_TOO_FEW_LANDMARKS.format(
                    name=audio.metadata.source_name, n=len(fingerprint), minimum=minimum
                ),
                n_landmarks=len(fingerprint),
                minimum=minimum,
            )
        song = self._repository.add_song(
            title=title,
            artist=artist,
            file_path=_file_path(source),
            duration_s=audio.metadata.duration_s,
            content_sha256=audio.metadata.content_sha256,
            fingerprint=fingerprint,
        )
        log.info("registered song %d %r with %d fingerprints", song.id, title, len(fingerprint))
        return song

    # ---------------------------------------------------------------- recognition
    def identify(self, source: Source) -> RecognitionResult:
        """Load a clip and identify it (docs/02 section 3.2).

        Args:
            source: Audio file path or seekable binary file object.

        Returns:
            The result; ``diagnostics.timings_ms`` has ``load``, ``preprocess``, ``stft``,
            ``peaks``, ``hashing``, ``lookup``, ``voting`` and ``total``.

        Raises:
            AudioError: The audio cannot be loaded (any subclass).
            ProcessingError: The prepared audio is shorter than one analysis frame.
            DatabaseError: The lookup failed.
        """
        started = time.perf_counter()
        audio = load_audio(source, self._config.audio)
        load_ms = (time.perf_counter() - started) * _MS_PER_S
        return self._identify(audio, started, {"load": load_ms})

    def identify_audio(self, audio: AudioData) -> RecognitionResult:
        """Identify already-decoded audio; as :meth:`identify` without the ``load`` timing.

        Args:
            audio: Decoded audio. Not modified.

        Returns:
            The result.

        Raises:
            SilentAudioError: The clip is silent.
            ProcessingError: The prepared audio is shorter than one analysis frame.
            DatabaseError: The lookup failed.
        """
        return self._identify(audio, time.perf_counter(), {})

    def _identify(
        self, audio: AudioData, started: float, timings: dict[str, float]
    ) -> RecognitionResult:
        """Fingerprint, match, and merge the stage timings."""
        artifacts = self._generator.analyze(audio)
        result = self._matcher.identify(artifacts.fingerprint)
        merged = {
            **timings,
            **artifacts.timings_ms,
            **result.diagnostics.timings_ms,
            "total": (time.perf_counter() - started) * _MS_PER_S,
        }
        diagnostics = dataclasses.replace(result.diagnostics, timings_ms=merged)
        log.info(
            "identified %s: %s (%s)",
            audio.metadata.source_name,
            result.status.value,
            result.diagnostics.reason,
        )
        return dataclasses.replace(result, diagnostics=diagnostics)

    def analyze(self, source: Source) -> AnalysisArtifacts:
        """Load a clip and return every intermediate (for the fingerprint explorer).

        Args:
            source: Audio file path or seekable binary file object.

        Returns:
            Prepared audio, spectrogram, peaks, fingerprint and stage timings.

        Raises:
            AudioError: The audio cannot be loaded (any subclass).
            ProcessingError: The prepared audio is shorter than one analysis frame.
        """
        return self._generator.analyze(load_audio(source, self._config.audio))

    # ---------------------------------------------------------------- library
    def list_songs(self) -> list[Song]:
        """Return every registered song, ordered by id."""
        return self._repository.list_songs()

    def remove_song(self, song_id: int) -> None:
        """Remove a song and its fingerprints.

        Args:
            song_id: The song.

        Raises:
            SongNotFoundError: No song has this id.
        """
        self._repository.remove_song(song_id)

    def stats(self) -> LibraryStats:
        """Return library counts and metadata."""
        return self._repository.stats()

    def verify(self) -> IntegrityReport:
        """Run the library's integrity checks (docs/06 section 10)."""
        return self._repository.verify_integrity()

    def close(self) -> None:
        """Close the library. Safe to call more than once."""
        self._repository.close()

    def __enter__(self) -> Recognizer:
        """Return ``self``."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the library."""
        self.close()
