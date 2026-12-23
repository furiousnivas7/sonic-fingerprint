"""Audio loading (docs/08 section 9.2: T-AUD-01..22; docs/04 sections 3, 4, 9).

Every audio file here is generated in code inside ``tmp_path``; none is committed.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import sonic_fingerprint
from sonic_fingerprint.audio.loader import MEMORY_SOURCE_NAME, SUPPORTED_FORMATS, load_audio
from sonic_fingerprint.config import AudioConfig
from sonic_fingerprint.errors import (
    AudioError,
    AudioFileNotFoundError,
    AudioTooLongError,
    AudioTooShortError,
    CorruptAudioError,
    EmptyAudioError,
    UnsupportedFormatError,
)

RATE = 44100
CONFIG = AudioConfig()
OGG_AVAILABLE = "OGG" in sf.available_formats()
MP3_AVAILABLE = "MP3" in sf.available_formats()
MP3_FRAME_SAMPLES = 1152  # samples per MPEG-1 Layer III frame: encoder padding granularity
PCM16_STEP = 1.0 / 2**15  # one 16-bit quantisation step
UNSUPPORTED_SUFFIX = "is not a supported audio file. Supported formats: WAV, FLAC, OGG, MP3."
MP3_HINT = "MP3 decoding needs libsndfile ≥ 1.1; upgrade soundfile."


# ------------------------------------------------------------------ helpers
@pytest.fixture
def mono(tone):  # type: ignore[no-untyped-def]
    """A 3 s, 1 kHz, amplitude-0.5 tone at 44.1 kHz (docs/04 section 12 test vector)."""
    return tone(1000.0, 3.0, sample_rate=RATE, amplitude=0.5)


@pytest.fixture
def mono_wav(tmp_path: Path, mono, write_wav) -> Path:  # type: ignore[no-untyped-def]
    """``mono`` written as a PCM_16 WAV."""
    return write_wav(tmp_path, mono, sample_rate=RATE, name="tone.wav")


# ---------------------------------------------------------------- happy paths
def test_t_aud_01_mono_wav_loads_as_2d_float32(mono_wav: Path) -> None:
    """T-AUD-01: mono WAV -> shape (n, 1), float32, correct rate and duration."""
    audio = load_audio(mono_wav, CONFIG)
    assert audio.samples.shape == (132300, 1)
    assert audio.samples.dtype == np.float32
    assert audio.sample_rate == RATE
    meta = audio.metadata
    assert (meta.format, meta.subtype, meta.sample_rate) == ("WAV", "PCM_16", RATE)
    assert (meta.n_channels, meta.n_samples) == (1, 132300)
    assert meta.duration_s == pytest.approx(3.0, abs=1e-12)  # 132300 / 44100, exact in binary
    assert meta.file_size_bytes == mono_wav.stat().st_size
    assert meta.source_name == "tone.wav"


def test_t_aud_02_stereo_wav_keeps_both_channels(tmp_path: Path, tone, write_wav) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-02: stereo WAV -> shape (n, 2), channels in order."""
    left, right = tone(1000.0, 3.0, sample_rate=RATE), tone(2000.0, 3.0, sample_rate=RATE)
    path = write_wav(tmp_path, np.stack([left, right], axis=1), sample_rate=RATE)
    audio = load_audio(path, CONFIG)
    assert audio.samples.shape == (132300, 2)
    assert audio.metadata.n_channels == 2
    np.testing.assert_allclose(audio.samples[:, 0], left, atol=PCM16_STEP)
    np.testing.assert_allclose(audio.samples[:, 1], right, atol=PCM16_STEP)


@pytest.mark.parametrize("rate", [44100, 48000])
def test_t_aud_03_sample_rate_and_duration_are_exact(  # type: ignore[no-untyped-def]
    tmp_path: Path, tone, write_wav, rate: int
) -> None:
    """T-AUD-03: rate and duration are exact for 44 100 and 48 000 Hz."""
    path = write_wav(tmp_path, tone(1000.0, 3.0, sample_rate=rate), sample_rate=rate)
    audio = load_audio(path, CONFIG)
    assert audio.sample_rate == audio.metadata.sample_rate == rate
    assert audio.metadata.n_samples == 3 * rate
    assert audio.metadata.duration_s == pytest.approx(3.0, abs=1e-12)  # integer ratio


def test_t_aud_04_flac_is_lossless_against_the_source_wav(  # type: ignore[no-untyped-def]
    tmp_path: Path, mono, write_audio
) -> None:
    """T-AUD-04: FLAC decodes to exactly the samples of the same PCM_16 data as WAV.

    The source is integer PCM on purpose: from *float* input libsndfile's WAV and FLAC
    encoders quantise differently (one 16-bit step on about half the samples, measured in
    Phase 02), which would test the encoders' rounding rather than FLAC's losslessness.
    """
    pcm = np.round(mono * np.iinfo(np.int16).max).astype(np.int16)
    wav = write_audio(tmp_path, pcm, RATE, name="a.wav", format="WAV", subtype="PCM_16")
    flac = write_audio(tmp_path, pcm, RATE, name="a.flac", format="FLAC", subtype="PCM_16")
    from_wav, from_flac = load_audio(wav, CONFIG), load_audio(flac, CONFIG)
    assert from_flac.metadata.format == "FLAC"
    np.testing.assert_array_equal(from_flac.samples, from_wav.samples)  # bit-exact: lossless


@pytest.mark.skipif(not OGG_AVAILABLE, reason="libsndfile lacks OGG/Vorbis support")
def test_t_aud_05_ogg_vorbis_loads(tmp_path: Path, mono, write_audio) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-05: OGG/Vorbis loads; rate and channel count are preserved."""
    path = write_audio(tmp_path, mono, RATE, name="a.ogg", format="OGG", subtype="VORBIS")
    audio = load_audio(path, CONFIG)
    assert (audio.metadata.format, audio.sample_rate) == ("OGG", RATE)
    assert audio.samples.shape[1] == 1
    assert audio.metadata.duration_s == pytest.approx(3.0, abs=1.0 / RATE)


@pytest.mark.skipif(not MP3_AVAILABLE, reason="MP3 not in soundfile.available_formats()")
def test_t_aud_06_mp3_loads(tmp_path: Path, mono, write_audio) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-06: MP3 loads. Encoders pad to whole frames, so length is within one frame."""
    path = write_audio(tmp_path, mono, RATE, name="a.mp3", format="MP3", subtype="MPEG_LAYER_III")
    audio = load_audio(path, CONFIG)
    assert (audio.metadata.format, audio.sample_rate) == ("MP3", RATE)
    assert abs(audio.metadata.n_samples - len(mono)) <= MP3_FRAME_SAMPLES


@pytest.mark.parametrize(("fmt", "subtype"), [("WAVEX", "PCM_24"), ("RF64", "PCM_16")])
def test_wav_variants_are_accepted_and_reported_as_wav(  # type: ignore[no-untyped-def]
    tmp_path: Path, mono, write_audio, fmt: str, subtype: str
) -> None:
    """docs/04 section 3.1: WAVEX and RF64 load and report ``format == "WAV"``."""
    path = write_audio(tmp_path, mono, RATE, name="v.wav", format=fmt, subtype=subtype)
    audio = load_audio(path, CONFIG)
    assert audio.metadata.format == "WAV"
    assert audio.metadata.subtype == subtype  # the encoding is kept as reported
    assert audio.metadata.format in SUPPORTED_FORMATS


# ------------------------------------------------------------------ bad input
def test_t_aud_07_missing_path(tmp_path: Path) -> None:
    """T-AUD-07: a missing path raises ``AudioFileNotFoundError``."""
    with pytest.raises(AudioFileNotFoundError) as excinfo:
        load_audio(tmp_path / "missing.wav", CONFIG)
    assert str(excinfo.value) == "Audio file not found: missing.wav"


def test_t_aud_08_directory_path(tmp_path: Path) -> None:
    """T-AUD-08: a directory is not a regular file."""
    folder = tmp_path / "album.wav"
    folder.mkdir()
    with pytest.raises(AudioFileNotFoundError, match=r"^Audio file not found: album\.wav$"):
        load_audio(folder, CONFIG)


def test_t_aud_09_zero_byte_file(tmp_path: Path) -> None:
    """T-AUD-09: a 0-byte file raises ``EmptyAudioError``."""
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(EmptyAudioError) as excinfo:
        load_audio(path, CONFIG)
    assert str(excinfo.value) == "empty.wav is empty (no audio samples)."


def test_t_aud_10_zero_frame_wav(tmp_path: Path, write_wav) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-10: a valid WAV header with zero frames raises ``EmptyAudioError``."""
    path = write_wav(tmp_path, np.zeros((0, 1), dtype=np.float32), sample_rate=RATE, name="z.wav")
    assert path.stat().st_size > 0  # the header exists; only the samples are missing
    with pytest.raises(EmptyAudioError, match=r"z\.wav is empty"):
        load_audio(path, CONFIG)


def test_t_aud_11_random_bytes(tmp_path: Path) -> None:
    """T-AUD-11: random bytes raise ``UnsupportedFormatError`` with the library error as cause."""
    path = tmp_path / "noise.wav"
    path.write_bytes(np.random.default_rng(0).bytes(20))
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_audio(path, CONFIG)
    assert str(excinfo.value) == f"noise.wav {UNSUPPORTED_SUFFIX}"
    assert isinstance(excinfo.value.__cause__, sf.LibsndfileError)


def test_t_aud_12_text_file(tmp_path: Path) -> None:
    """T-AUD-12: a text file raises ``UnsupportedFormatError``."""
    path = tmp_path / "notes.txt"
    path.write_text("These are not the samples you are looking for.\n" * 20)
    with pytest.raises(UnsupportedFormatError, match=r"notes\.txt is not a supported"):
        load_audio(path, CONFIG)


def test_t_aud_13_wav_named_txt_loads_by_content(tmp_path: Path, mono, write_audio) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-13: format is decided by content, not extension."""
    path = write_audio(tmp_path, mono, RATE, name="notaudio.txt", format="WAV", subtype="PCM_16")
    audio = load_audio(path, CONFIG)
    assert audio.metadata.format == "WAV"
    assert audio.metadata.source_name == "notaudio.txt"


def test_t_aud_14_decodable_but_unsupported_aiff(tmp_path: Path, mono, write_audio) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-14: AIFF decodes in libsndfile but is outside the supported set."""
    path = write_audio(tmp_path, mono, RATE, name="a.aiff", format="AIFF", subtype="PCM_16")
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_audio(path, CONFIG)
    assert str(excinfo.value) == f"a.aiff {UNSUPPORTED_SUFFIX}"


def test_t_aud_15_too_short(tmp_path: Path, tone, write_wav) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-15: 0.5 s raises ``AudioTooShortError`` with ``duration_s`` and ``minimum_s``."""
    path = write_wav(tmp_path, tone(1000.0, 0.5, sample_rate=RATE), sample_rate=RATE, name="s.wav")
    with pytest.raises(AudioTooShortError) as excinfo:
        load_audio(path, CONFIG)
    assert excinfo.value.duration_s == pytest.approx(0.5, abs=1e-12)
    assert excinfo.value.minimum_s == CONFIG.min_duration_s
    assert str(excinfo.value) == "s.wav is 0.50 s long; at least 1.0 s is required."


def test_t_aud_16_too_long_is_rejected_before_decoding(  # type: ignore[no-untyped-def]
    mono_wav: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-AUD-16: an over-long header raises ``AudioTooLongError`` without decoding."""

    def decode_must_not_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("soundfile.read was called for an over-long file")

    monkeypatch.setattr(sf, "read", decode_must_not_run)
    short_limit = AudioConfig(min_duration_s=1.0, max_duration_s=2.0)
    with pytest.raises(AudioTooLongError) as excinfo:
        load_audio(mono_wav, short_limit)
    assert excinfo.value.duration_s == pytest.approx(3.0, abs=1e-12)
    assert excinfo.value.maximum_s == 2.0
    assert str(excinfo.value) == "tone.wav is 3.0 s long; the maximum is 2 s."


def test_t_aud_17_nan_in_float_wav(tmp_path: Path, mono, write_wav) -> None:  # type: ignore[no-untyped-def]
    """T-AUD-17: NaN in a float WAV raises ``CorruptAudioError``."""
    bad = mono.copy()
    bad[1000] = np.nan
    path = write_wav(tmp_path, bad, sample_rate=RATE, name="nan.wav", subtype="FLOAT")
    with pytest.raises(CorruptAudioError) as excinfo:
        load_audio(path, CONFIG)
    assert (
        str(excinfo.value)
        == "nan.wav could not be decoded: audio contains NaN or infinite samples."
    )


def test_decode_failure_is_corrupt_audio_with_cause(  # type: ignore[no-untyped-def]
    mono_wav: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """docs/04 section 3.3 step 7: a decoder error becomes ``CorruptAudioError`` (cause kept)."""
    failure = sf.LibsndfileError(1, "simulated decode failure: ")

    def failing_read(*args: object, **kwargs: object) -> None:
        raise failure

    monkeypatch.setattr(sf, "read", failing_read)
    with pytest.raises(CorruptAudioError) as excinfo:
        load_audio(mono_wav, CONFIG)
    assert str(excinfo.value).startswith("tone.wav could not be decoded: ")
    assert excinfo.value.__cause__ is failure


# ------------------------------------------------------------- file objects
def test_t_aud_18_binary_io_input_and_content_hash(mono_wav: Path) -> None:
    """T-AUD-18: a ``BinaryIO`` works and ``content_sha256`` equals the file's SHA-256."""
    data = mono_wav.read_bytes()
    expected = hashlib.sha256(data).hexdigest()
    from_path = load_audio(mono_wav, CONFIG)
    stream = io.BytesIO(data)
    stream.seek(17)  # the loader reads from the start, whatever the position
    from_stream = load_audio(stream, CONFIG)
    assert from_path.metadata.content_sha256 == from_stream.metadata.content_sha256 == expected
    np.testing.assert_array_equal(from_stream.samples, from_path.samples)
    assert from_stream.metadata.source_name == MEMORY_SOURCE_NAME
    assert from_stream.metadata.file_size_bytes == len(data)


def test_open_file_object_reports_its_file_name(mono_wav: Path) -> None:
    """A file object's string ``name`` supplies the basename (never the directory)."""
    with mono_wav.open("rb") as handle:
        audio = load_audio(handle, CONFIG)
    assert audio.metadata.source_name == "tone.wav"


def test_read_error_while_hashing_is_cannot_be_read(mono_wav: Path) -> None:
    """docs/04 section 3.3 step 2: an ``OSError`` mid-read (I/O error, evicted cloud file)."""
    failure = OSError(5, "Input/output error")

    class FailingRead(io.BytesIO):
        name = "/somewhere/private/flaky.wav"

        def read(self, size: int | None = -1, /) -> bytes:
            raise failure

    with pytest.raises(AudioFileNotFoundError) as excinfo:
        load_audio(FailingRead(mono_wav.read_bytes()), CONFIG)
    assert str(excinfo.value) == "Audio file cannot be read: flaky.wav."
    assert excinfo.value.__cause__ is failure


def test_header_with_frames_but_nothing_decoded_is_empty(  # type: ignore[no-untyped-def]
    mono_wav: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Step 8: frames in the header but zero decoded samples is ``EmptyAudioError``."""
    monkeypatch.setattr(sf, "read", lambda *a, **k: (np.zeros((0, 1), np.float32), RATE))
    with pytest.raises(EmptyAudioError, match=r"^tone\.wav is empty"):
        load_audio(mono_wav, CONFIG)


def test_empty_stream_raises_empty_audio() -> None:
    """A 0-byte file object raises ``EmptyAudioError`` naming ``<memory>``."""
    with pytest.raises(EmptyAudioError, match="<memory> is empty"):
        load_audio(io.BytesIO(b""), CONFIG)


def test_non_seekable_stream_is_a_type_error(mono_wav: Path) -> None:
    """docs/04 section 3.3: a non-seekable stream is a programming error, not an audio error."""

    class OneWay(io.BytesIO):
        def seekable(self) -> bool:
            return False

    with pytest.raises(TypeError, match="seekable"):
        load_audio(OneWay(mono_wav.read_bytes()), CONFIG)


# ------------------------------------------------------------ invariants
def test_t_aud_19_source_file_is_unchanged(mono_wav: Path) -> None:
    """T-AUD-19: loading leaves the source bytes untouched."""
    before = mono_wav.read_bytes()
    load_audio(mono_wav, CONFIG)
    assert mono_wav.read_bytes() == before


def test_t_aud_20_samples_are_float32_2d_and_read_only(mono_wav: Path) -> None:
    """T-AUD-20: the returned array is float32, 2-D, and read-only."""
    samples = load_audio(mono_wav, CONFIG).samples
    assert samples.dtype == np.float32
    assert samples.ndim == 2
    assert not samples.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        samples[0, 0] = 1.0


def test_t_aud_21_truncated_wav_loads_as_a_shorter_file(mono_wav: Path) -> None:
    """T-AUD-21 (characterisation): a truncated WAV is indistinguishable from a short one.

    This documents the limitation in docs/04 section 3.3; it is not desired behaviour.
    """
    data = mono_wav.read_bytes()
    full = load_audio(mono_wav, CONFIG)
    keep_samples = RATE * 3 // 2  # 1.5 s of 16-bit mono
    header_bytes = len(data) - full.metadata.n_samples * 2
    mono_wav.write_bytes(data[: header_bytes + keep_samples * 2])
    truncated = load_audio(mono_wav, CONFIG)
    assert truncated.metadata.n_samples == keep_samples
    assert truncated.metadata.duration_s == pytest.approx(1.5, abs=1e-12)


def test_loading_is_deterministic(mono_wav: Path) -> None:
    """Two loads of the same file are identical (NFR-01)."""
    a, b = load_audio(mono_wav, CONFIG), load_audio(mono_wav, CONFIG)
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.metadata == b.metadata


def test_header_and_decoded_mismatch_warns_and_counts_decoded_samples(  # type: ignore[no-untyped-def]
    mono_wav: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Step 9: a mismatch is logged at WARNING; metadata describes what was decoded."""
    real_read = sf.read

    def short_read(*args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        data, rate = real_read(*args, **kwargs)
        return data[:-100], rate

    monkeypatch.setattr(sf, "read", short_read)
    with caplog.at_level(logging.WARNING, logger="sonic_fingerprint.audio.loader"):
        audio = load_audio(mono_wav, CONFIG)
    assert audio.metadata.n_samples == 132300 - 100
    assert audio.metadata.duration_s == pytest.approx((132300 - 100) / RATE)
    assert "header says 132300 frames, decoded 132200" in caplog.text


# ----------------------------------------------------------- messages and names
def test_t_aud_22_messages_name_the_file_not_the_directory(  # type: ignore[no-untyped-def]
    tmp_path: Path, tone, write_wav
) -> None:
    """T-AUD-22: every error message carries the file name and never the directory path."""
    (tmp_path / "empty.wav").write_bytes(b"")
    (tmp_path / "junk.wav").write_bytes(b"\x00" * 64)
    write_wav(tmp_path, tone(1000.0, 0.2, sample_rate=RATE), sample_rate=RATE, name="short.wav")
    cases = ["missing.wav", "empty.wav", "junk.wav", "short.wav"]
    for name in cases:
        with pytest.raises(AudioError) as excinfo:
            load_audio(tmp_path / name, CONFIG)
        message = str(excinfo.value)
        assert name in message
        assert str(tmp_path) not in message


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions and a non-root user",
)
def test_unreadable_file_raises_not_found_with_cannot_be_read(mono_wav: Path) -> None:
    """docs/04 sections 4 and 9: a file that exists but cannot be opened."""
    mono_wav.chmod(0)
    try:
        with pytest.raises(AudioFileNotFoundError) as excinfo:
            load_audio(mono_wav, CONFIG)
    finally:
        mono_wav.chmod(0o600)
    assert str(excinfo.value) == "Audio file cannot be read: tone.wav."
    assert isinstance(excinfo.value.__cause__, PermissionError)


@pytest.mark.parametrize("head", [b"ID3\x04\x00", b"\xff\xfb\x90\x00"], ids=["id3", "frame-sync"])
def test_mp3_like_input_gets_an_upgrade_hint_when_mp3_is_unsupported(  # type: ignore[no-untyped-def]
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, head: bytes
) -> None:
    """docs/04 sections 3.3 and 9: MP3-looking input plus no MP3 support -> upgrade hint."""
    without_mp3 = {k: v for k, v in sf.available_formats().items() if k != "MP3"}
    monkeypatch.setattr(sf, "available_formats", lambda: without_mp3)
    path = tmp_path / "song.mp3"
    path.write_bytes(head + b"\x00" * 64)  # not decodable either way
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_audio(path, CONFIG)
    assert str(excinfo.value) == f"song.mp3 {UNSUPPORTED_SUFFIX} {MP3_HINT}"


def test_non_mp3_garbage_gets_no_upgrade_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hint is only for MP3-looking input."""
    without_mp3 = {k: v for k, v in sf.available_formats().items() if k != "MP3"}
    monkeypatch.setattr(sf, "available_formats", lambda: without_mp3)
    path = tmp_path / "junk.bin"
    path.write_bytes(b"\x00" * 64)
    with pytest.raises(UnsupportedFormatError) as excinfo:
        load_audio(path, CONFIG)
    assert "libsndfile" not in str(excinfo.value)


def test_every_failure_is_an_audio_error() -> None:
    """The CLI maps ``AudioError`` to exit code 3, so nothing else may escape for bad input."""
    for exc in (
        AudioFileNotFoundError,
        EmptyAudioError,
        UnsupportedFormatError,
        CorruptAudioError,
        AudioTooShortError,
        AudioTooLongError,
    ):
        assert issubclass(exc, AudioError)


def test_load_audio_is_public_api() -> None:
    """docs/07 section 9.1: ``load_audio`` is exported from the package."""
    assert sonic_fingerprint.load_audio is load_audio
    assert "load_audio" in sonic_fingerprint.__all__
