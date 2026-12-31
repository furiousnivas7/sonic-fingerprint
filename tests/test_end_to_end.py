"""End-to-end tests (docs/08 section 10: T-E2E-01, 02, 03 and 06).

A ten-song synthetic library is built from WAV files through ``Recognizer``. These tests
show that the pipeline works end to end; synthetic audio is not evidence about real music.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import soundfile as sf

from sonic_fingerprint.config import EngineConfig
from sonic_fingerprint.engine import Recognizer
from sonic_fingerprint.evaluation.augment import add_noise, crop
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import MatchStatus, RecognitionResult

pytestmark = pytest.mark.integration

FS = 11025  # tests/conftest.py TEST_SAMPLE_RATE
N_SONGS = 10
SONG_S = 30.0
EXCERPT_S = 5.0
EXCERPTS_PER_SONG = 2
SEED = 2026


def _songs() -> list[npt.NDArray[np.float32]]:
    return [make_song(1000 + k, SONG_S, FS) for k in range(N_SONGS)]


def test_t_e2e_01_every_clean_excerpt_is_identified(
    tmp_path: Path, write_wav: Callable[..., Path]
) -> None:
    songs = _songs()
    rng = np.random.default_rng(SEED)
    n_excerpt = round(EXCERPT_S * FS)
    with Recognizer.open(EngineConfig(), db_path=tmp_path / "library.sqlite3") as engine:
        ids = [
            engine.register_song(write_wav(tmp_path, s, name=f"ref{k}.wav"), title=f"Song {k}").id
            for k, s in enumerate(songs)
        ]
        failures = []
        for k, samples in enumerate(songs):
            for j in range(EXCERPTS_PER_SONG):
                start = int(rng.integers(0, samples.size - n_excerpt))
                clip = write_wav(tmp_path, samples[start : start + n_excerpt], name=f"q{k}_{j}.wav")
                result = engine.identify(clip)
                expected_offset = start * engine.config.fingerprint.sample_rate / FS
                expected_offset /= engine.config.fingerprint.hop_length
                if (
                    result.status is MatchStatus.NO_MATCH
                    or result.best is None
                    or result.best.song_id != ids[k]
                    or abs(result.best.offset_frames - expected_offset) > 1
                ):
                    failures.append((k, start, result.status, result.diagnostics.reason))
    assert failures == []


def test_t_e2e_02_a_fresh_process_identifies_from_the_stored_library(
    tmp_path: Path, write_wav: Callable[..., Path]
) -> None:
    songs = _songs()[:3]
    db = tmp_path / "library.sqlite3"
    with Recognizer.open(EngineConfig(), db_path=db) as engine:
        ids = [
            engine.register_song(write_wav(tmp_path, s, name=f"ref{k}.wav"), title=f"Song {k}").id
            for k, s in enumerate(songs)
        ]
    start = 7 * FS + 321
    clip = write_wav(tmp_path, songs[2][start : start + round(EXCERPT_S * FS)], name="clip.wav")
    code = (
        "import json, sys\n"
        "from sonic_fingerprint import Recognizer\n"
        "with Recognizer.open(db_path=sys.argv[1]) as engine:\n"
        "    result = engine.identify(sys.argv[2])\n"
        "print(json.dumps([result.status.value, result.best.song_id if result.best else None]))\n"
    )
    process = subprocess.run(
        [sys.executable, "-c", code, str(db), str(clip)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert process.returncode == 0, process.stderr
    status, song_id = json.loads(process.stdout)
    assert status != MatchStatus.NO_MATCH.value
    assert song_id == ids[2]


# ------------------------------------------------------------------------ Phase 09
NOISY_SNR_DB = 10.0  # T-E2E-06: white noise at 10 dB SNR
NOISY_PER_SONG = 4
NOISY_MIN_TOP1 = 0.80  # T-E2E-06 bar (provisional; synthetic)
N_UNKNOWN = 40
UNKNOWN_SEEDS = range(9600, 9600 + N_UNKNOWN)  # never used for library songs


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Recognizer, list[int], Path]]:
    """The ten 30 s songs of T-E2E-01, registered from FLOAT WAV files."""
    folder = tmp_path_factory.mktemp("e2e09")
    with Recognizer.open(EngineConfig(), db_path=folder / "library.sqlite3") as engine:
        ids = []
        for k, samples in enumerate(_songs()):
            path = folder / f"ref{k}.wav"
            sf.write(path, samples, FS, subtype="FLOAT")
            ids.append(engine.register_song(path, title=f"Song {k}").id)
        yield engine, ids, folder


def _identify_samples(
    engine: Recognizer, folder: Path, samples: npt.NDArray[np.float32]
) -> RecognitionResult:
    path = folder / "query.wav"
    sf.write(path, samples, FS, subtype="FLOAT")  # FLOAT: added noise may exceed full scale
    return engine.identify(path)


def test_t_e2e_03_unknown_synthetic_clips_are_rejected(
    built: tuple[Recognizer, list[int], Path],
) -> None:
    engine, _, folder = built
    accepted = []
    for seed in UNKNOWN_SEEDS:
        result = _identify_samples(engine, folder, make_song(seed, EXCERPT_S, FS))
        if result.status is not MatchStatus.NO_MATCH or result.best is not None:
            accepted.append((seed, result.status, result.diagnostics.best_votes))
    assert accepted == []


def test_t_e2e_06_noisy_excerpts_are_mostly_identified(
    built: tuple[Recognizer, list[int], Path],
) -> None:
    engine, ids, folder = built
    rng = np.random.default_rng(SEED)
    correct, total = 0, 0
    for k, samples in enumerate(_songs()):
        for _ in range(NOISY_PER_SONG):
            start = int(rng.integers(0, samples.size - round(EXCERPT_S * FS) + 1))
            clip = add_noise(crop(samples, FS, start, EXCERPT_S), NOISY_SNR_DB, "white", rng)
            result = _identify_samples(engine, folder, clip)
            total += 1
            correct += result.best is not None and result.best.song_id == ids[k]
    assert correct / total >= NOISY_MIN_TOP1, f"{correct}/{total}"
