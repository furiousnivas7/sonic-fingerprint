"""Validate and decode audio files into ``AudioData`` (docs/04 section 3; Phase 02).

This is Stage A of the pipeline. It is the only module that knows about audio file
formats, and it turns every way an input can be unusable into one specific
:class:`~sonic_fingerprint.errors.AudioError` subclass.

Failures are classified by the *stage* at which they happen (exists, non-empty,
recognised, supported, duration, decodable, finite), never by the text of a library
error: soundfile raises the same ``LibsndfileError`` for a missing file, a 0-byte file,
and random bytes (docs/04 section 3.3), so the pre-checks come first.

Format validity is decided by the file's content, never its extension (docs/04 section
3.2). The extension appears only in messages, as part of the file name.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO

import numpy as np
import numpy.typing as npt
import soundfile as sf

from sonic_fingerprint.config import AudioConfig
from sonic_fingerprint.errors import (
    AudioFileNotFoundError,
    AudioTooLongError,
    AudioTooShortError,
    CorruptAudioError,
    EmptyAudioError,
    UnsupportedFormatError,
)
from sonic_fingerprint.models import AudioData, AudioMetadata

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ constants
_SUPPORTED_ORDER: tuple[str, ...] = ("WAV", "FLAC", "OGG", "MP3")

SUPPORTED_FORMATS: frozenset[str] = frozenset(_SUPPORTED_ORDER)
"""Formats the loader accepts, as libsndfile names them (docs/04 section 3.1)."""

FORMAT_ALIASES: Mapping[str, str] = MappingProxyType({"WAVEX": "WAV", "RF64": "WAV"})
"""WAV variants that libsndfile reports under their own names; accepted as ``"WAV"``."""

HASH_CHUNK_BYTES = 1 << 20
"""Read size for the streaming SHA-256 of the source bytes: 1 MiB (docs/04 section 3.3, step 2)."""

MEMORY_SOURCE_NAME = "<memory>"
"""``source_name`` of a file object that carries no usable file name (docs/07 section 3)."""

# MP3 detection for the upgrade hint (docs/04 section 3.3 notes): an ID3v2 tag, or an MPEG
# audio frame header, whose first 11 bits are the frame sync (all ones).
_ID3_TAG = b"ID3"
_MPEG_SYNC_BYTE = 0xFF  # first byte: sync bits 1-8
_MPEG_SYNC_MASK = 0xE0  # second byte: sync bits 9-11
_MPEG_SYNC_LENGTH = 2  # the sync spans the first two bytes
_MP3_SNIFF_BYTES = len(_ID3_TAG)

# Message templates, docs/04 section 9. `{name}` is a file NAME, never a path.
MSG_NOT_FOUND = "Audio file not found: {name}"
MSG_UNREADABLE = "Audio file cannot be read: {name}."
MSG_EMPTY = "{name} is empty (no audio samples)."
MSG_UNSUPPORTED = (
    "{name} is not a supported audio file. Supported formats: " + ", ".join(_SUPPORTED_ORDER) + "."
)
MSG_MP3_HINT = " MP3 decoding needs libsndfile ≥ 1.1; upgrade soundfile."
MSG_CORRUPT = "{name} could not be decoded: {reason}."
MSG_TOO_SHORT = "{name} is {duration:.2f} s long; at least {minimum:.1f} s is required."
MSG_TOO_LONG = "{name} is {duration:.1f} s long; the maximum is {maximum:.0f} s."

_REASON_UNDECODABLE = "the audio data is damaged or incomplete"
_REASON_NON_FINITE = "audio contains NaN or infinite samples"


# --------------------------------------------------------------------- public API
def load_audio(source: str | os.PathLike[str] | BinaryIO, config: AudioConfig) -> AudioData:
    """Validate and decode an audio file or seekable binary file object.

    Implements docs/04 section 3.3. The source is only read, never modified.

    Args:
        source: A file path, or a seekable binary file object (read from its start,
            whatever its current position). A file object's ``name`` attribute, when it
            is a string, supplies the file name used in messages and metadata.
        config: Duration limits (``min_duration_s``, ``max_duration_s``).

    Returns:
        The decoded audio. ``samples`` is ``float32`` with shape
        ``(n_samples, n_channels)`` (2-D even for mono), finite, and read-only;
        integer PCM is scaled to ``[-1, 1)``.

    Raises:
        AudioFileNotFoundError: The path does not exist, is not a regular file, or cannot
            be read.
        EmptyAudioError: The input has zero bytes or decodes to zero samples.
        UnsupportedFormatError: The content is not a recognised audio file, or its
            format is not WAV, FLAC, OGG, or MP3.
        CorruptAudioError: The audio data cannot be decoded, or contains NaN/Inf.
        AudioTooShortError: The duration is below ``config.min_duration_s``.
        AudioTooLongError: The duration is above ``config.max_duration_s`` (checked from
            the header, before decoding).
        TypeError: ``source`` is a file object that is not seekable (programming error).
    """
    if isinstance(source, str | os.PathLike):
        path = Path(source)
        name = path.name
        # Step 1: explicit pre-checks, because soundfile cannot tell these cases apart.
        if not path.is_file():
            raise AudioFileNotFoundError(MSG_NOT_FOUND.format(name=name))
        size = path.stat().st_size
        if size == 0:
            raise EmptyAudioError(MSG_EMPTY.format(name=name))
        try:
            handle = path.open("rb")
        except OSError as exc:  # exists but unreadable, e.g. permission denied
            raise AudioFileNotFoundError(MSG_UNREADABLE.format(name=name)) from exc
        with handle:
            return _load_from_handle(handle, size, name, config)

    stream = source
    if not stream.seekable():
        raise TypeError("load_audio needs a seekable binary file object (docs/04 section 3.3).")
    name = _stream_name(stream)
    stream.seek(0, io.SEEK_END)
    size = stream.tell()
    stream.seek(0)
    if size == 0:
        raise EmptyAudioError(MSG_EMPTY.format(name=name))
    return _load_from_handle(stream, size, name, config)


# ------------------------------------------------------------------- internals
def _stream_name(handle: BinaryIO) -> str:
    """Return the file *name* of a file object, or ``"<memory>"`` if it has none."""
    raw = getattr(handle, "name", None)
    if isinstance(raw, str):
        base = Path(raw).name
        if base:
            return base
    return MEMORY_SOURCE_NAME


def _looks_like_mp3(head: bytes) -> bool:
    """Return whether ``head`` starts like an MP3 file (ID3v2 tag or MPEG frame sync)."""
    if head.startswith(_ID3_TAG):
        return True
    return (
        len(head) >= _MPEG_SYNC_LENGTH
        and head[0] == _MPEG_SYNC_BYTE
        and (head[1] & _MPEG_SYNC_MASK) == _MPEG_SYNC_MASK
    )


def _sha256_and_head(handle: BinaryIO, name: str) -> tuple[str, bytes]:
    """Hash the whole stream in chunks (step 2) and keep its first bytes for MP3 sniffing."""
    digest = hashlib.sha256()
    head = b""
    try:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            if not head:
                head = chunk[:_MP3_SNIFF_BYTES]
            digest.update(chunk)
        handle.seek(0)
    except OSError as exc:  # e.g. an I/O error or an evicted cloud file mid-read
        raise AudioFileNotFoundError(MSG_UNREADABLE.format(name=name)) from exc
    return digest.hexdigest(), head


def _load_from_handle(handle: BinaryIO, size: int, name: str, config: AudioConfig) -> AudioData:
    """Steps 2-10 of docs/04 section 3.3 on an open, seekable, non-empty stream."""
    content_sha256, head = _sha256_and_head(handle, name)

    # Step 3: is it a recognised audio container at all?
    try:
        info = sf.info(handle)
    except sf.LibsndfileError as exc:
        message = MSG_UNSUPPORTED.format(name=name)
        if _looks_like_mp3(head) and "MP3" not in sf.available_formats():
            message += MSG_MP3_HINT
        raise UnsupportedFormatError(message) from exc

    # Step 4: is it one of the supported formats? (WAV variants count as WAV.)
    reported_format: str = info.format
    audio_format = FORMAT_ALIASES.get(reported_format, reported_format)
    if audio_format not in SUPPORTED_FORMATS:
        log.debug("rejected %s: libsndfile format %s is not supported", name, reported_format)
        raise UnsupportedFormatError(MSG_UNSUPPORTED.format(name=name))

    # Steps 5-6: header-based checks, BEFORE decoding, so an over-long file is never decoded.
    header_frames: int = info.frames
    sample_rate: int = info.samplerate
    if header_frames == 0:
        raise EmptyAudioError(MSG_EMPTY.format(name=name))
    header_duration_s = header_frames / sample_rate
    if header_duration_s < config.min_duration_s:
        raise AudioTooShortError(
            MSG_TOO_SHORT.format(
                name=name, duration=header_duration_s, minimum=config.min_duration_s
            ),
            duration_s=header_duration_s,
            minimum_s=config.min_duration_s,
        )
    if header_duration_s > config.max_duration_s:
        raise AudioTooLongError(
            MSG_TOO_LONG.format(
                name=name, duration=header_duration_s, maximum=config.max_duration_s
            ),
            duration_s=header_duration_s,
            maximum_s=config.max_duration_s,
        )

    # Step 7: decode.
    handle.seek(0)
    try:
        decoded, _ = sf.read(handle, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise CorruptAudioError(MSG_CORRUPT.format(name=name, reason=_REASON_UNDECODABLE)) from exc
    samples: npt.NDArray[np.float32] = np.asarray(decoded, dtype=np.float32)

    # Step 8: the decoded data itself must be usable.
    if samples.shape[0] == 0:
        raise EmptyAudioError(MSG_EMPTY.format(name=name))
    if not np.isfinite(samples).all():
        raise CorruptAudioError(MSG_CORRUPT.format(name=name, reason=_REASON_NON_FINITE))

    # Step 9: a header/decoded mismatch is worth knowing about, but is not an error.
    if samples.shape[0] != header_frames:
        log.warning("%s: header says %d frames, decoded %d", name, header_frames, samples.shape[0])

    # Step 10: freeze and describe. Counts come from what was decoded (docs/04 section 3.3).
    samples.flags.writeable = False
    n_samples, n_channels = samples.shape
    metadata = AudioMetadata(
        format=audio_format,
        subtype=info.subtype,
        sample_rate=sample_rate,
        n_channels=n_channels,
        n_samples=n_samples,
        duration_s=n_samples / sample_rate,
        file_size_bytes=size,
        content_sha256=content_sha256,
        source_name=name,
    )
    log.debug(
        "loaded %s: %s/%s, %d Hz, %d ch, %.2f s",
        name,
        audio_format,
        metadata.subtype,
        sample_rate,
        n_channels,
        metadata.duration_s,
    )
    return AudioData(samples=samples, sample_rate=sample_rate, metadata=metadata)
