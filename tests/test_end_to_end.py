"""End-to-end tests (docs/08 section 10: T-E2E-01 and T-E2E-02).

A ten-song synthetic library is built from WAV files through ``Recognizer``. These tests
show that the pipeline works end to end; synthetic audio is not evidence about real music.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import EngineConfig
from sonic_fingerprint.engine import Recognizer
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.models import MatchStatus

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
