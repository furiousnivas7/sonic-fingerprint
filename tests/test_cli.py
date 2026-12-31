"""Tests for the command line (docs/07 section 10; docs/08 section 10, T-E2E-04 and T-E2E-05).

Most tests call ``main()`` in-process; the ``integration`` tests run the installed module
in a fresh interpreter. Audio is generated with ``make_song``; synthetic results check
behaviour, not accuracy on real music.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import sqlite3
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from sonic_fingerprint.engine import Recognizer
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.logging_utils import PACKAGE_LOGGER_NAME
from sonic_fingerprint.main import (
    EXIT_AUDIO,
    EXIT_DATABASE,
    EXIT_DUPLICATE,
    EXIT_NOT_FOUND,
    EXIT_OK,
    EXIT_UNEXPECTED,
    EXIT_USAGE,
    EXIT_VERIFY_FAILED,
    format_result,
    main,
)
from sonic_fingerprint.models import (
    MatchCandidate,
    MatchDiagnostics,
    MatchStatus,
    RecognitionResult,
)

FS = 11025  # tests/conftest.py TEST_SAMPLE_RATE
SONG_S = 15.0
EXCERPT_START = 2 * FS + 50
EXCERPT_S = 5


@pytest.fixture(autouse=True)
def _restore_package_logger() -> Iterator[None]:
    """``main()`` configures the package logger; leave it as found for later tests."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@dataclasses.dataclass(frozen=True)
class Files:
    db: Path
    refs: list[Path]
    clip: Path  # an excerpt of refs[1]


@pytest.fixture
def files(tmp_path: Path, write_wav: Callable[..., Path]) -> Files:
    folder = tmp_path / "audio"
    folder.mkdir()
    songs = [make_song(800 + k, SONG_S, FS) for k in range(3)]
    refs = [write_wav(folder, s, name=f"ref{k}.wav") for k, s in enumerate(songs)]
    clip = songs[1][EXCERPT_START : EXCERPT_START + EXCERPT_S * FS]
    return Files(tmp_path / "library.sqlite3", refs, write_wav(folder, clip, name="clip.wav"))


def _cli(files: Files, *args: str) -> int:
    return main(["--db", str(files.db), *args])


def _register_all(files: Files) -> None:
    for k, ref in enumerate(files.refs):
        assert _cli(files, "register", str(ref), "--title", f"Song {k}", "--artist", "Synth") == 0


# ------------------------------------------------------------------------ commands
def test_register_prints_one_line(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(files, "register", str(files.refs[0]), "--title", "Song 0") == EXIT_OK
    out = capsys.readouterr().out
    assert out.startswith('registered id=1 "Song 0" (')
    assert out.rstrip().endswith("fingerprints, 15.0s)")
    assert out.count("\n") == 1


def test_identify_prints_the_match(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    _register_all(files)
    capsys.readouterr()
    assert _cli(files, "identify", str(files.clip)) == EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "status: STRONG_MATCH (strong)"
    assert lines[1].startswith('match: id=2 "Song 1" by Synth, offset 2.0')
    assert "(not a probability)" in lines[2]
    assert lines[3].split() == ["rank", "id", "votes", "unique", "offset_s", "title"]
    assert lines[4].split()[:2] == ["1", "2"]
    assert lines[-1].startswith("query: 5.0s; landmarks ")


def test_identify_json_is_the_result_with_enums_as_strings(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    _register_all(files)
    capsys.readouterr()
    assert _cli(files, "identify", str(files.clip), "--json", "--top", "2") == EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert set(data) == {f.name for f in dataclasses.fields(RecognitionResult)}
    assert data["status"] == "STRONG_MATCH"
    assert data["best"]["song_id"] == 2
    assert data["best"] == data["candidates"][0]
    assert len(data["candidates"]) <= 2
    assert set(data["diagnostics"]["timings_ms"]) >= {"load", "lookup", "voting", "total"}


def test_top_limits_the_candidates(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    _register_all(files)
    capsys.readouterr()
    assert _cli(files, "identify", str(files.refs[0]), "--json", "--top", "1") == EXIT_OK
    assert len(json.loads(capsys.readouterr().out)["candidates"]) == 1


def test_identify_no_match_still_exits_zero(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _cli(files, "identify", str(files.clip)) == EXIT_OK  # empty library
    lines = capsys.readouterr().out.splitlines()
    assert lines[:2] == ["status: NO_MATCH (no_hash_hits)", "match: none"]


def test_list_stats_remove_verify(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(files, "list") == EXIT_OK
    assert capsys.readouterr().out.split() == [
        "id",
        "title",
        "artist",
        "duration_s",
        "fingerprints",
    ]
    _register_all(files)
    capsys.readouterr()
    assert _cli(files, "list") == EXIT_OK
    rows = capsys.readouterr().out.splitlines()[1:]
    assert [row.split()[:3] for row in rows] == [[str(k + 1), "Song", str(k)] for k in range(3)]

    assert _cli(files, "stats") == EXIT_OK
    stats = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert stats["n_songs"] == "3"
    assert stats["schema_version"] == "1"
    assert set(stats) >= {"n_fingerprints", "total_duration_s", "config_id"}

    assert _cli(files, "remove", "2") == EXIT_OK
    assert capsys.readouterr().out == "removed id=2\n"

    assert _cli(files, "verify") == EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 7
    assert all(": ok (" in line for line in lines[:-1])
    assert lines[-1] == "all 6 checks passed"


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == EXIT_OK
    assert "register" in capsys.readouterr().out


# ------------------------------------------------------------------------ T-E2E-05 errors
def _error_line(capsys: pytest.CaptureFixture[str]) -> str:
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1, captured.err
    assert lines[0].startswith("error: ")
    assert "Traceback" not in captured.err
    return lines[0]


def test_t_e2e_05_bad_audio_file_exits_3(
    files: Files, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "not-audio.wav"
    bad.write_bytes(b"this is not audio")
    assert _cli(files, "register", str(bad), "--title", "Bad") == EXIT_AUDIO
    _error_line(capsys)
    assert _cli(files, "identify", str(tmp_path / "missing.wav")) == EXIT_AUDIO
    assert "missing.wav" in _error_line(capsys)


def test_t_e2e_05_duplicate_exits_4_and_skip_writes_nothing(
    files: Files, capsys: pytest.CaptureFixture[str]
) -> None:
    ref = str(files.refs[0])
    assert _cli(files, "register", ref, "--title", "Song 0") == EXIT_OK
    capsys.readouterr()
    assert _cli(files, "register", ref, "--title", "Again") == EXIT_DUPLICATE
    assert "song id 1" in _error_line(capsys)
    with Recognizer.open(db_path=files.db) as engine:
        before = engine.stats()
    assert _cli(files, "register", ref, "--title", "Again", "--on-duplicate", "skip") == EXIT_OK
    assert capsys.readouterr().out == 'skipped: already registered as id=1 "Song 0"\n'
    with Recognizer.open(db_path=files.db) as engine:
        assert engine.stats() == before


def test_t_e2e_05_missing_song_exits_6(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    assert _cli(files, "remove", "99") == EXIT_NOT_FOUND
    assert "99" in _error_line(capsys)


def test_too_few_landmarks_exits_3(
    files: Files,
    tmp_path: Path,
    write_wav: Callable[..., Path],
    tone: Callable[..., object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = write_wav(tmp_path, tone(440.0, 2.0), name="tone.wav")
    assert _cli(files, "register", str(path), "--title", "Tone") == EXIT_AUDIO
    assert "landmarks" in _error_line(capsys)


def test_database_and_configuration_errors_exit_5(
    files: Files, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--db", str(tmp_path), "list"]) == EXIT_DATABASE  # a folder, not a file
    _error_line(capsys)
    missing = tmp_path / "missing.toml"
    assert main(["--config", str(missing), "--db", str(files.db), "list"]) == EXIT_DATABASE
    assert "missing.toml" in _error_line(capsys)


def test_failed_integrity_check_exits_7(files: Files, capsys: pytest.CaptureFixture[str]) -> None:
    _register_all(files)
    with sqlite3.connect(files.db) as conn:  # corrupt a cached count behind the library's back
        conn.execute("UPDATE songs SET n_fingerprints = n_fingerprints + 1 WHERE id = 2")
    conn.close()
    capsys.readouterr()
    assert _cli(files, "verify") == EXIT_VERIFY_FAILED
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("n_fingerprints: FAILED") for line in lines)
    assert lines[-1] == "1 of 6 checks failed"


@pytest.mark.parametrize(
    "args",
    [
        ["register", "x.wav"],  # --title is required
        ["register", "x.wav", "--title", "   "],
        ["identify", "x.wav", "--top", "0"],
        ["remove", "two"],
        ["--log-level", "LOUD", "list"],
        ["dance"],
    ],
)
def test_usage_errors_exit_2(args: list[str]) -> None:
    with pytest.raises(SystemExit) as info:
        main(args)
    assert info.value.code == EXIT_USAGE


def test_unexpected_errors_exit_1_with_a_traceback_only_at_debug(
    files: Files, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def explode(*args: object, **kwargs: object) -> Recognizer:
        raise RuntimeError("boom")

    monkeypatch.setattr(Recognizer, "open", explode)
    assert _cli(files, "list") == EXIT_UNEXPECTED
    assert _error_line(capsys) == "error: unexpected RuntimeError: boom"
    assert _cli(files, "--log-level", "DEBUG", "list") == EXIT_UNEXPECTED
    err = capsys.readouterr().err
    assert "Traceback" in err
    assert err.rstrip().endswith("error: unexpected RuntimeError: boom")


# ------------------------------------------------------------------------ formatting
def test_format_result_without_best_or_artist() -> None:
    diagnostics = MatchDiagnostics(
        n_query_landmarks=0,
        n_unique_query_hashes=0,
        n_hash_hits=0,
        n_candidate_songs=0,
        best_votes=0,
        runner_up_votes=0,
        vote_ratio=0.0,
        reason="insufficient_landmarks",
        timings_ms={},
    )
    result = RecognitionResult(MatchStatus.NO_MATCH, None, (), diagnostics, 1.0, "cfg")
    assert format_result(result) == [
        "status: NO_MATCH (insufficient_landmarks)",
        "match: none",
        "query: 1.0s; landmarks 0; hash hits 0; candidate songs 0",
    ]
    candidate = MatchCandidate(4, "Title", "", 60, 55, 10, 0.23, 0.9)
    accepted = dataclasses.replace(
        result,
        status=MatchStatus.STRONG_MATCH,
        best=candidate,
        candidates=(candidate,),
        diagnostics=dataclasses.replace(diagnostics, best_votes=60, reason="strong"),
    )
    assert format_result(accepted)[1] == 'match: id=4 "Title", offset 0.23s'


# ------------------------------------------------------------------------ T-E2E-04 subprocess
def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "sonic_fingerprint", *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )


@pytest.mark.integration
@pytest.mark.slow
def test_t_e2e_04_every_command_through_a_fresh_interpreter(files: Files) -> None:
    db = ["--db", str(files.db)]
    for k, ref in enumerate(files.refs):
        result = _run(*db, "register", str(ref), "--title", f"Song {k}")
        assert result.returncode == EXIT_OK, result.stderr
        assert result.stdout.startswith(f'registered id={k + 1} "Song {k}"')

    result = _run(*db, "identify", str(files.clip), "--json")
    assert result.returncode == EXIT_OK, result.stderr
    assert json.loads(result.stdout)["best"]["song_id"] == 2

    result = _run(*db, "list")
    assert (result.returncode, len(result.stdout.splitlines())) == (EXIT_OK, 4)
    result = _run(*db, "remove", "3")
    assert (result.returncode, result.stdout) == (EXIT_OK, "removed id=3\n")
    result = _run(*db, "stats")
    assert result.returncode == EXIT_OK
    assert "n_songs: 2" in result.stdout.splitlines()
    result = _run(*db, "verify")
    assert result.returncode == EXIT_OK
    assert result.stdout.splitlines()[-1] == "all 6 checks passed"


@pytest.mark.integration
def test_t_e2e_05_errors_through_a_fresh_interpreter(files: Files) -> None:
    result = _run("--db", str(files.db), "identify", str(files.db.parent / "missing.wav"))
    assert result.returncode == EXIT_AUDIO
    assert result.stdout == ""
    assert result.stderr.count("\n") == 1
    assert result.stderr.startswith("error: ")
    assert "Traceback" not in result.stderr
