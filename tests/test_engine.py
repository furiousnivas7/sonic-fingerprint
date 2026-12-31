"""Tests for ``engine.Recognizer`` (docs/07 section 9; docs/02 section 3).

Audio is generated with ``make_song`` and written to ``tmp_path``. Results on synthetic
audio check correctness; they are not evidence about real music.
"""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import EngineConfig, LibraryConfig
from sonic_fingerprint.engine import Recognizer
from sonic_fingerprint.errors import (
    AudioFileNotFoundError,
    ConfigMismatchError,
    DatabaseError,
    DuplicateSongError,
    InsufficientLandmarksError,
    SongNotFoundError,
)
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import AudioData, MatchStatus

FS = 11025  # tests/conftest.py TEST_SAMPLE_RATE; equal to the fingerprint rate, so no resampling
SONG_S = 15.0
IDENTIFY_STAGES = {"load", "preprocess", "stft", "peaks", "hashing", "lookup", "voting", "total"}


def _song(seed: int) -> npt.NDArray[np.float32]:
    return make_song(seed, SONG_S, FS)


@pytest.fixture
def recognizer(tmp_path: Path) -> Iterator[Recognizer]:
    """A recognizer over a new library in ``tmp_path``."""
    with Recognizer.open(EngineConfig(), db_path=tmp_path / "library.sqlite3") as engine:
        yield engine


@pytest.fixture
def songs(tmp_path: Path, write_wav: Callable[..., Path]) -> dict[str, Path]:
    """Three reference songs and one 5 s excerpt of the second, as WAV files."""
    folder = tmp_path / "audio"
    folder.mkdir()
    paths = {f"ref{k}": write_wav(folder, _song(500 + k), name=f"ref{k}.wav") for k in range(3)}
    excerpt = _song(501)[3 * FS + 77 : 8 * FS + 77]
    paths["excerpt"] = write_wav(folder, excerpt, name="excerpt.wav")
    return paths


# ------------------------------------------------------------------------ register + identify
def test_registered_song_is_identified_from_an_excerpt(
    recognizer: Recognizer, songs: dict[str, Path]
) -> None:
    ids = [recognizer.register_song(songs[f"ref{k}"], title=f"Song {k}").id for k in range(3)]
    result = recognizer.identify(songs["excerpt"])
    assert result.status is MatchStatus.STRONG_MATCH
    assert result.best is not None
    assert result.best.song_id == ids[1]
    assert result.best.title == "Song 1"
    assert result.best.offset_seconds == pytest.approx(3 + 77 / FS, abs=0.05)
    assert set(result.diagnostics.timings_ms) == IDENTIFY_STAGES
    timings = result.diagnostics.timings_ms
    assert timings["total"] >= max(v for k, v in timings.items() if k != "total")


def test_identify_audio_has_every_timing_but_load(
    recognizer: Recognizer, songs: dict[str, Path], audio_data: Callable[..., AudioData]
) -> None:
    recognizer.register_song(songs["ref0"], title="Song 0")
    result = recognizer.identify_audio(audio_data(_song(500)[: 5 * FS]))
    assert result.status is MatchStatus.STRONG_MATCH
    assert set(result.diagnostics.timings_ms) == IDENTIFY_STAGES - {"load"}


def test_register_returns_the_stored_song(recognizer: Recognizer, songs: dict[str, Path]) -> None:
    song = recognizer.register_song(songs["ref0"], title="Song 0", artist="Someone")
    assert (song.title, song.artist) == ("Song 0", "Someone")
    assert song.file_path == str(songs["ref0"].resolve())
    assert song.duration_s == pytest.approx(SONG_S)
    assert song.n_fingerprints >= recognizer.config.library.min_reference_landmarks
    assert recognizer.list_songs() == [song]


def test_file_object_source_stores_no_path(recognizer: Recognizer, songs: dict[str, Path]) -> None:
    song = recognizer.register_song(io.BytesIO(songs["ref2"].read_bytes()), title="From bytes")
    assert song.file_path is None


# ------------------------------------------------------------------------ duplicates
def test_duplicate_raises_by_default_and_writes_nothing(
    recognizer: Recognizer, songs: dict[str, Path]
) -> None:
    first = recognizer.register_song(songs["ref0"], title="Song 0")
    with pytest.raises(DuplicateSongError) as info:
        recognizer.register_song(songs["ref0"], title="Again")
    assert info.value.existing_song_id == first.id
    assert str(first.id) in str(info.value)
    assert recognizer.stats().n_songs == 1


def test_skip_returns_the_existing_song_and_writes_nothing(
    recognizer: Recognizer, songs: dict[str, Path]
) -> None:
    first = recognizer.register_song(songs["ref0"], title="Song 0")
    before = recognizer.stats()
    again = recognizer.register_song(songs["ref0"], title="Again", on_duplicate="skip")
    assert again == first
    assert recognizer.stats() == before


def test_the_configured_duplicate_policy_applies_when_none_is_given(
    tmp_path: Path, songs: dict[str, Path]
) -> None:
    config = EngineConfig(library=LibraryConfig(on_duplicate="skip"))
    with Recognizer.open(config, db_path=tmp_path / "skip.sqlite3") as engine:
        first = engine.register_song(songs["ref0"], title="Song 0")
        assert engine.register_song(songs["ref0"], title="Again") == first
        with pytest.raises(DuplicateSongError):
            engine.register_song(songs["ref0"], title="Again", on_duplicate="error")


# ------------------------------------------------------------------------ landmark minimum
def test_too_few_landmarks_is_refused_and_writes_nothing(
    recognizer: Recognizer,
    tmp_path: Path,
    write_wav: Callable[..., Path],
    tone: Callable[..., npt.NDArray[np.float32]],
) -> None:
    path = write_wav(tmp_path, tone(440.0, 2.0), name="tone.wav")
    with pytest.raises(InsufficientLandmarksError) as info:
        recognizer.register_song(path, title="Tone")
    minimum = recognizer.config.library.min_reference_landmarks
    assert info.value.minimum == minimum
    assert 0 <= info.value.n_landmarks < minimum
    assert "tone.wav" in str(info.value)
    assert recognizer.stats().n_songs == 0


def test_audio_errors_propagate(recognizer: Recognizer, tmp_path: Path) -> None:
    with pytest.raises(AudioFileNotFoundError):
        recognizer.register_song(tmp_path / "missing.wav", title="Missing")
    with pytest.raises(AudioFileNotFoundError):
        recognizer.identify(tmp_path / "missing.wav")


# ------------------------------------------------------------------------ open
def test_open_reads_the_library_path_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "from-env.sqlite3"
    monkeypatch.setenv("SONIC_FP_DB", str(path))
    with Recognizer.open() as engine:
        assert engine.config.library.db_path == str(path)
    assert path.exists()


def test_db_path_argument_overrides_the_configuration(tmp_path: Path) -> None:
    config = EngineConfig(library=LibraryConfig(db_path=str(tmp_path / "configured.sqlite3")))
    with Recognizer.open(config, db_path=tmp_path / "chosen.sqlite3") as engine:
        assert engine.config.library.db_path == str(tmp_path / "chosen.sqlite3")
    assert (tmp_path / "chosen.sqlite3").exists()
    assert not (tmp_path / "configured.sqlite3").exists()


def test_a_library_from_another_fingerprint_configuration_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "library.sqlite3"
    Recognizer.open(EngineConfig(), db_path=path).close()
    base = EngineConfig()
    other = dataclasses.replace(
        base,
        fingerprint=dataclasses.replace(base.fingerprint, fan_out=base.fingerprint.fan_out + 1),
    )
    with pytest.raises(ConfigMismatchError):
        Recognizer.open(other, db_path=path)


def test_the_library_persists_across_recognizers(tmp_path: Path, songs: dict[str, Path]) -> None:
    path = tmp_path / "library.sqlite3"
    with Recognizer.open(EngineConfig(), db_path=path) as engine:
        song = engine.register_song(songs["ref1"], title="Song 1")
    with Recognizer.open(EngineConfig(), db_path=path) as engine:
        result = engine.identify(songs["excerpt"])
    assert result.best is not None
    assert result.best.song_id == song.id


# ------------------------------------------------------------------------ library operations
def test_remove_stats_verify_and_analyze(recognizer: Recognizer, songs: dict[str, Path]) -> None:
    song = recognizer.register_song(songs["ref0"], title="Song 0")
    stats = recognizer.stats()
    assert (stats.n_songs, stats.n_fingerprints) == (1, song.n_fingerprints)
    assert recognizer.verify().ok
    artifacts = recognizer.analyze(songs["ref0"])
    assert len(artifacts.fingerprint) == song.n_fingerprints
    assert set(artifacts.timings_ms) == {"preprocess", "stft", "peaks", "hashing"}
    recognizer.remove_song(song.id)
    assert recognizer.list_songs() == []
    with pytest.raises(SongNotFoundError):
        recognizer.remove_song(song.id)


def test_close_is_idempotent_and_closes_the_library(tmp_path: Path) -> None:
    engine = Recognizer.open(EngineConfig(), db_path=tmp_path / "library.sqlite3")
    engine.close()
    engine.close()
    with pytest.raises(DatabaseError):
        engine.list_songs()
