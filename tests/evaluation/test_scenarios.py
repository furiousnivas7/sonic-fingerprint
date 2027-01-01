"""Tests for ``evaluation.scenarios``, ``evaluation.benchmark`` and the evaluation command line.

Covers T-EV-12 (linear scan equals indexed lookup on a built library) and the docs/08
section 8 reproducibility check, on a small dataset of generated songs written to a
temporary folder. These runs check the plumbing; their numbers say nothing about music.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from candidate_config import CANDIDATE_OFFSET_TOLERANCE_FRAMES

from sonic_fingerprint.config import EngineConfig, MatchingConfig
from sonic_fingerprint.database.repository import LinearScanIndex
from sonic_fingerprint.evaluation import __main__ as cli
from sonic_fingerprint.evaluation import benchmark, scenarios
from sonic_fingerprint.evaluation.dataset import (
    Track,
    file_sha256,
    load_manifest,
    split_tracks,
    write_manifest,
)
from sonic_fingerprint.evaluation.metrics import QueryRecord, latency_summary
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.logging_utils import PACKAGE_LOGGER_NAME
from sonic_fingerprint.matching.matcher import SongVote, decide
from sonic_fingerprint.models import MatchStatus

RATE = 22050
SECONDS = 20.0
N_TRACKS = 10
CANDIDATE_BASE = EngineConfig(
    matching=MatchingConfig(offset_tolerance_frames=CANDIDATE_OFFSET_TOLERANCE_FRAMES)
)


@pytest.fixture(autouse=True)
def _restore_package_logger() -> Iterator[None]:
    """``cli.main()`` configures the package logger; leave it as found for later tests."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    yield
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Ten generated songs (PCM WAV at 22.05 kHz) and their manifest."""
    root = tmp_path_factory.mktemp("evaluation-data")
    (root / "audio").mkdir()
    ids = [(f"syn_{i:02d}", "ab"[i % 2]) for i in range(N_TRACKS)]
    split = split_tracks(ids)
    tracks = []
    for i, (track_id, genre) in enumerate(ids):
        path = root / "audio" / f"{track_id}.wav"
        sf.write(path, make_song(7000 + i, SECONDS, RATE), RATE, subtype="PCM_16")
        pool, role = split[track_id]
        tracks.append(
            Track(
                track_id, "synthetic", "generated", f"Song {i}", "", "generated for tests",
                "none", SECONDS, file_sha256(path), pool, role, f"audio/{track_id}.wav", genre,
            )
        )  # fmt: skip
    write_manifest(root / "tracks.csv", tracks)
    yield root


def _run(dataset_dir: Path, out: Path, *extra: str) -> int:
    return cli.main(
        [
            "run",
            "--manifest", str(dataset_dir / "tracks.csv"),
            "--data-dir", str(dataset_dir),
            "--out", str(out),
            "--per-length", "1",
            *extra,
        ]
    )  # fmt: skip


def _only_result(out: Path) -> dict[str, object]:
    (path,) = out.glob("*.json")
    result: dict[str, object] = json.loads(path.read_text())
    return result


# ------------------------------------------------------------------------ definitions
def test_every_variant_gives_a_valid_configuration() -> None:
    for scenario in scenarios.SCENARIOS.values():
        assert scenario.conditions, scenario.id
        assert scenario.variants[0] == scenarios.BASELINE
        for variant in scenario.variants:
            config = scenarios.configure(EngineConfig(), variant)
            for section, key, value in variant.overrides:
                assert getattr(getattr(config, section), key) == value


def test_scenario_ids_cover_the_plan() -> None:
    expected = {f"EV-0{i}" for i in range(1, 9)} | {f"EXP-0{i}" for i in range(1, 10)}
    assert set(scenarios.SCENARIOS) == expected
    with pytest.raises(ValueError, match="unknown scenario 'EV-99'"):
        scenarios.get_scenario("EV-99")


def test_experiments_use_the_protocol_conditions() -> None:
    for number in (1, 2, 3, 4, 5, 6, 7, 8):
        scenario = scenarios.SCENARIOS[f"EXP-0{number}"]
        assert scenario.conditions == scenarios.PROTOCOL
        assert scenario.unknown


def test_configure_leaves_the_base_alone() -> None:
    base = EngineConfig()
    variant = scenarios.Variant("x", (("matching", "min_votes", 7), ("fingerprint", "fan_out", 3)))
    changed = scenarios.configure(base, variant)
    assert (changed.matching.min_votes, changed.fingerprint.fan_out) == (7, 3)
    assert base == EngineConfig()


@pytest.mark.parametrize(
    "condition",
    [c for s in scenarios.SCENARIOS.values() for c in s.conditions if c.augmentation != "mp3"],
    ids=lambda c: c.name,
)
def test_apply_condition_runs_every_condition(condition: scenarios.Condition) -> None:
    excerpt = make_song(1, 2.0, 11025)
    out = scenarios.apply_condition(condition, excerpt, 11025, np.random.default_rng(0))
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    if condition.augmentation not in ("speed",):
        assert out.shape == excerpt.shape


def test_condition_param_names_the_missing_key() -> None:
    with pytest.raises(ValueError, match="'snr_db'"):
        scenarios.Condition("broken", 5.0, "noise").param("snr_db")


def test_audio_from_array_is_read_only_mono() -> None:
    audio = scenarios.audio_from_array(np.zeros(100), 8000, "x")
    assert audio.samples.shape == (100, 1)
    assert not audio.samples.flags.writeable
    assert audio.metadata.duration_s == pytest.approx(100 / 8000)


# ------------------------------------------------------------------------ threshold sweep
def _vote_record(best: int, runner_up: int, truth: int | None, landmarks: int = 50) -> QueryRecord:
    return QueryRecord(
        truth=truth,
        status=MatchStatus.NO_MATCH,
        best_song_id=None,
        candidate_ids=(1, 2) if runner_up else ((1,) if best else ()),
        best_offset_frames=None,
        true_offset_frames=None,
        best_votes=best,
        runner_up_votes=runner_up,
        n_query_landmarks=landmarks,
    )


@pytest.mark.parametrize(
    ("best", "runner_up", "min_votes", "min_ratio"),
    [(20, 0, 20, 2.0), (19, 0, 20, 2.0), (40, 21, 10, 2.0), (40, 20, 10, 2.0), (0, 0, 5, 1.5)],
)
def test_accepts_applies_the_engine_rule(
    best: int, runner_up: int, min_votes: int, min_ratio: float
) -> None:
    record = _vote_record(best, runner_up, 1)
    ranked = [SongVote(1, best, 0, 0)] + ([SongVote(2, runner_up, 0, 0)] if runner_up else [])
    ranked = ranked if best else []
    config = MatchingConfig(
        min_votes=min_votes, strong_votes=max(50, min_votes), min_ratio=min_ratio
    )
    status, _ = decide(50, ranked, config)
    assert scenarios.accepts(record, min_votes, min_ratio, 50) == (
        status is not MatchStatus.NO_MATCH
    )


def test_threshold_grid_moves_monotonically() -> None:
    records = [_vote_record(v, v // 4, 1) for v in (8, 15, 30, 60)] + [
        _vote_record(v, 1, None) for v in (6, 9, 13)
    ]
    grid = scenarios.threshold_grid(records, strong_votes=50)
    assert len(grid) == len(scenarios.MIN_VOTES_GRID) * len(scenarios.MIN_RATIO_GRID)
    at_ratio = [p for p in grid if p["min_ratio"] == 2.0]
    recalls = [p["recall"]["value"] for p in at_ratio]
    fars = [p["false_accept_rate"]["value"] for p in at_ratio]
    assert recalls == sorted(recalls, reverse=True)
    assert fars == sorted(fars, reverse=True)
    assert fars[-1] == 0.0


# ------------------------------------------------------------------------ benchmark
def test_time_calls_discards_warmups_and_counts_runs() -> None:
    calls = []
    summary = benchmark.time_calls(lambda: calls.append(1), warmup=2, runs=5)
    assert len(calls) == 7
    assert summary.n == 5
    with pytest.raises(ValueError, match="runs"):
        benchmark.time_calls(lambda: None, runs=0)


def test_stage_latencies_summarise_each_stage() -> None:
    timings = [{"stft": 1.0, "total": 3.0}, {"stft": 2.0, "total": 5.0}, {"total": 4.0}]
    stages = benchmark.stage_latencies(timings)
    assert list(stages) == ["stft", "total"]
    assert stages["total"] == latency_summary([3.0, 5.0, 4.0])
    assert stages["stft"].n == 2


def test_environment_has_versions_but_no_host_name() -> None:
    facts = benchmark.environment()
    for key in ("python", "numpy", "scipy", "soundfile", "sqlite", "machine", "os"):
        assert facts[key], key
    assert "node" not in facts and "hostname" not in facts


def test_t_ev_12_linear_scan_equals_indexed_lookup(dataset_dir: Path, tmp_path: Path) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"]
    config = EngineConfig()
    library = scenarios.build_library(
        tracks, dataset_dir, tmp_path / "lib.sqlite3", config, size=12
    )
    try:
        assert library.n_filler == 12 - len(tracks)
        assert library.repository.stats().n_songs == 12
        rng = np.random.default_rng(3)
        everything = np.concatenate(library.hashes).astype(np.int64)
        queries = [rng.choice(everything, 200) for _ in range(5)]
        queries.append(np.array([2**24 + 12345], dtype=np.int64))  # a hash nobody has
        report = benchmark.compare_lookups(
            library.repository, LinearScanIndex(library.repository), queries
        )
        assert report.n_queries == 6
        assert report.n_mismatched == 0
        assert report.speedup > 0
    finally:
        library.repository.close()
    with pytest.raises(ValueError, match="at least one query"):
        benchmark.compare_lookups(library.repository, library.repository, [])


def test_same_hits_spots_a_difference(dataset_dir: Path, tmp_path: Path) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"][:1]
    library = scenarios.build_library(tracks, dataset_dir, tmp_path / "l.sqlite3", EngineConfig())
    try:
        hashes = np.concatenate(library.hashes)[:50].astype(np.int64)
        hits = library.repository.lookup(hashes)
        other = dataclasses.replace(hits, anchor_frames=hits.anchor_frames + 1)
        assert benchmark.same_hits(hits, hits)
        assert not benchmark.same_hits(hits, other)
    finally:
        library.repository.close()


def test_build_library_records_tracks_it_cannot_register(dataset_dir: Path, tmp_path: Path) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"][:2]
    broken = dataclasses.replace(tracks[1], track_id="missing", file="audio/none.wav")
    strict = dataclasses.replace(
        EngineConfig(),
        library=dataclasses.replace(EngineConfig().library, min_reference_landmarks=10**9),
    )
    library = scenarios.build_library(
        [tracks[0], broken], dataset_dir, tmp_path / "a.sqlite3", strict
    )
    try:
        assert set(library.failed) == {tracks[0].track_id, "missing"}
        assert "landmarks" in library.failed[tracks[0].track_id]
        assert library.song_of_track == {}
    finally:
        library.repository.close()
    with pytest.raises(ValueError, match="library_size"):
        scenarios.build_library(tracks, dataset_dir, tmp_path / "b.sqlite3", EngineConfig(), size=0)


# ------------------------------------------------------------------------ command line
@pytest.mark.integration
def test_run_writes_a_result_that_reproduces(dataset_dir: Path, tmp_path: Path) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    assert _run(dataset_dir, first, "--scenario", "EV-06", "--pool", "dev") == cli.EXIT_OK
    assert _run(dataset_dir, second, "--scenario", "EV-06", "--pool", "dev") == cli.EXIT_OK
    a, b = _only_result(first), _only_result(second)
    assert scenarios.accuracy_view(a) == scenarios.accuracy_view(b)
    for key in ("git_sha", "dirty", "created_at", "environment", "variants", "dataset"):
        assert key in a, key
    assert a["scenario"] == "EV-06"
    assert a["pool"] == "dev"
    results = a["results"]
    assert isinstance(results, dict)
    assert set(results) == {"clean-10s", "clean-5s", "clean-3s", "clean-2s", "all"}
    all_queries = results["all"]
    assert all_queries["n_unknown"] > 0  # unknown tracks are queried at every length
    assert all_queries["outcomes"]["WA"] == 0
    assert "threshold_grid" in a["variants"][0]  # type: ignore[index]
    assert not list((dataset_dir / "work").glob("run-*"))  # libraries are cleaned up


@pytest.mark.integration
def test_the_test_pool_runs_once_per_configuration(dataset_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "results"
    arguments = ("--scenario", "EV-01", "--pool", "test")
    assert _run(dataset_dir, out, *arguments) == cli.EXIT_OK
    assert _run(dataset_dir, out, *arguments) == cli.EXIT_REFUSED
    assert len(list(out.glob("*.json"))) == 1
    assert _run(dataset_dir, out, "--scenario", "EV-01", "--pool", "dev") == cli.EXIT_OK


@pytest.mark.integration
def test_scale_run_reports_identical_lookups(dataset_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "scale"
    assert _run(dataset_dir, out, "--scenario", "EV-08", "--pool", "dev", "--sizes", "2,8") == 0
    result = _only_result(out)
    variants = result["variants"]
    assert isinstance(variants, list)
    assert [v["library_size"] for v in variants] == [2, 8]
    for variant in variants:
        assert variant["lookup"]["n_mismatched"] == 0
        assert variant["library"]["n_songs"] == variant["library_size"]
        assert variant["db_size_bytes"] > 0
    assert variants[1]["library"]["n_filler"] > 0


def test_verify_and_scenarios_commands(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = str(dataset_dir / "tracks.csv")
    assert cli.main(["verify", "--manifest", manifest, "--data-dir", str(dataset_dir)]) == 0
    assert f"{N_TRACKS} files match" in capsys.readouterr().out
    assert cli.main(["scenarios"]) == 0
    assert "EXP-07\tDecision thresholds" in capsys.readouterr().out
    assert cli.main(["verify", "--manifest", manifest, "--data-dir", str(tmp_path)]) == 3
    assert "missing" in capsys.readouterr().err


def test_bad_inputs_give_one_line_errors(
    dataset_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(dataset_dir, tmp_path, "--scenario", "EV-99", "--pool", "dev") == cli.EXIT_DATASET
    assert "unknown scenario" in capsys.readouterr().err
    bad = tmp_path / "bad.toml"
    bad.write_text("[matching]\nmin_votes = -1\n")
    code = _run(dataset_dir, tmp_path, "--scenario", "EV-01", "--pool", "dev", "--config", str(bad))
    assert code == cli.EXIT_CONFIG
    with pytest.raises(SystemExit) as stop:
        cli.main(["run", "--sizes", "0,5"])
    assert stop.value.code == cli.EXIT_USAGE


def test_unexpected_errors_are_reported_without_a_traceback(
    dataset_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def explode(*_: object, **__: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(scenarios, "run_scenario", explode)
    assert (
        _run(dataset_dir, tmp_path, "--scenario", "EV-01", "--pool", "dev") == cli.EXIT_UNEXPECTED
    )
    err = capsys.readouterr().err
    assert "unexpected RuntimeError: boom" in err
    assert "Traceback" not in err


def test_git_state_without_a_repository(tmp_path: Path) -> None:
    assert cli.git_state(tmp_path) == (cli.UNKNOWN_SHA, None)


def test_git_state_without_git(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli.shutil, "which", lambda _: None)
    assert cli.git_state(tmp_path) == (cli.UNKNOWN_SHA, None)


def test_git_state_in_this_repository() -> None:
    sha, dirty = cli.git_state(Path(__file__).resolve().parent)
    if sha == cli.UNKNOWN_SHA:
        pytest.skip("not run from a git checkout")
    assert len(sha) >= 7
    assert isinstance(dirty, bool)


def test_wilson_bounds_in_results_are_inside_zero_one(dataset_dir: Path, tmp_path: Path) -> None:
    out = tmp_path / "w"
    assert _run(dataset_dir, out, "--scenario", "EV-01", "--pool", "dev") == 0
    result = _only_result(out)
    results = result["results"]
    assert isinstance(results, dict)
    for summary in results.values():
        for key in ("top1", "top5", "recall"):
            share = summary[key]
            low, high = share["ci95"]
            assert 0.0 <= low <= share["value"] <= high <= 1.0
            assert share["n"] == summary["n_known"]
        assert math.isfinite(summary["offset_error_median"])


# ------------------------------------------------------------------------ edge paths
def test_run_queries_counts_refused_excerpts_and_skips_unreadable_tracks(
    dataset_dir: Path, tmp_path: Path
) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"][:1]
    config = EngineConfig()
    library = scenarios.build_library(tracks, dataset_dir, tmp_path / "q.sqlite3", config)
    tiny = scenarios.Scenario("T", "too short to analyse", (scenarios.Condition("tiny", 0.05),))
    broken = dataclasses.replace(tracks[0], track_id="gone", file="audio/gone.wav")
    try:
        recognizer = scenarios.Recognizer(library.repository, config)
        run = scenarios.run_queries(
            tiny, recognizer, [(tracks[0], 1), (broken, None)], dataset_dir, seed=1, per_length=3
        )
    finally:
        library.repository.close()
    assert run.input_rejected == {"tiny": 3}  # shorter than one analysis frame
    assert run.records == {"tiny": []}
    assert len(run.digests) == 1  # the unreadable track was skipped


def test_run_scenario_needs_library_tracks(dataset_dir: Path) -> None:
    tracks = [
        dataclasses.replace(t, role="unknown") for t in load_manifest(dataset_dir / "tracks.csv")
    ]
    with pytest.raises(ValueError, match="no library tracks"):
        scenarios.run_scenario(
            scenarios.SCENARIOS["EV-01"], tracks, dataset_dir, "dev", EngineConfig()
        )


@pytest.mark.ffmpeg
@pytest.mark.skipif(cli.shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_apply_condition_runs_the_mp3_conditions() -> None:
    excerpt = make_song(1, 2.0, 44100)
    for condition in scenarios.SCENARIOS["EV-04"].conditions:
        out = scenarios.apply_condition(condition, excerpt, 44100, np.random.default_rng(0))
        assert out.dtype == np.float32
        assert abs(out.size - excerpt.size) <= 2 * 1152 + 1152  # codec delay and padding


@pytest.mark.parametrize(
    "arguments",
    [["--per-length", "0"], ["--sizes", "a,b"], ["--sizes", ""], ["--library-size", "-2"]],
)
def test_bad_numbers_are_usage_errors(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as stop:
        cli.main(
            ["run", "--manifest", "m", "--data-dir", "d", "--scenario", "EV-01", "--pool", "dev",
             "--out", "o", *arguments]
        )  # fmt: skip
    assert stop.value.code == cli.EXIT_USAGE


def test_seed_option_changes_the_excerpts(dataset_dir: Path, tmp_path: Path) -> None:
    for seed, folder in ((42, "a"), (7, "b")):
        assert _run(dataset_dir, tmp_path / folder, "--scenario", "EV-01", "--pool", "dev",
                    "--seed", str(seed)) == 0  # fmt: skip
    a, b = _only_result(tmp_path / "a"), _only_result(tmp_path / "b")
    assert (a["seed"], b["seed"]) == (42, 7)
    assert a["variants"][0]["queries_sha256"] != b["variants"][0]["queries_sha256"]  # type: ignore[index]


def test_unreadable_files_in_the_results_folder_do_not_block_a_test_run(
    dataset_dir: Path, tmp_path: Path
) -> None:
    out = tmp_path / "r"
    out.mkdir()
    (out / "EV-01_test_garbage.json").write_text("{not json")
    assert _run(dataset_dir, out, "--scenario", "EV-01", "--pool", "test") == cli.EXIT_OK


def test_speedup_is_linear_over_indexed(dataset_dir: Path, tmp_path: Path) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"][:2]
    library = scenarios.build_library(tracks, dataset_dir, tmp_path / "s.sqlite3", EngineConfig())
    try:
        queries = [np.concatenate(library.hashes)[:300].astype(np.int64)] * 5
        report = benchmark.compare_lookups(
            library.repository, LinearScanIndex(library.repository), queries
        )
    finally:
        library.repository.close()
    assert report.speedup == pytest.approx(report.linear_ms.median / report.indexed_ms.median)


def test_threshold_grid_applies_min_ratio() -> None:
    records = [_vote_record(30, 20, 1)]  # ratio 1.5
    grid = scenarios.threshold_grid(records, strong_votes=50)
    recall = {(p["min_votes"], p["min_ratio"]): p["recall"]["value"] for p in grid}
    assert recall[(20, 1.25)] == 1.0
    assert recall[(20, 1.5)] == 1.0  # a ratio of exactly min_ratio is accepted
    assert recall[(20, 2.0)] == 0.0


@pytest.mark.integration
def test_variants_run_with_their_own_configuration(dataset_dir: Path) -> None:
    tracks = load_manifest(dataset_dir / "tracks.csv")
    result = scenarios.run_scenario(
        scenarios.SCENARIOS["EXP-06"], tracks, dataset_dir, "dev", CANDIDATE_BASE,
        per_length=1, max_unknown=1,
    )  # fmt: skip
    tolerances = [v["matching_config"]["offset_tolerance_frames"] for v in result["variants"]]
    assert tolerances == [CANDIDATE_OFFSET_TOLERANCE_FRAMES, 0, 2]
    fan_outs = scenarios.run_scenario(
        scenarios.Scenario("T", "fan-out", (scenarios._clean(2.0),),
                           variants=scenarios._variants(("fingerprint", "fan_out", 3))),
        tracks, dataset_dir, "dev", EngineConfig(), per_length=1,
    )["variants"]  # fmt: skip
    assert [v["fingerprint_config"]["fan_out"] for v in fan_outs] == [5, 3]
    assert fan_outs[1]["library"]["n_fingerprints"] < fan_outs[0]["library"]["n_fingerprints"]


def test_each_condition_draws_its_own_noise(dataset_dir: Path, tmp_path: Path) -> None:
    tracks = [t for t in load_manifest(dataset_dir / "tracks.csv") if t.role == "library"][:2]
    config = EngineConfig()
    library = scenarios.build_library(tracks, dataset_dir, tmp_path / "n.sqlite3", config)
    twins = scenarios.Scenario(
        "T", "same condition twice",
        (scenarios._noise("white", 0.0, 3.0), dataclasses.replace(
            scenarios._noise("white", 0.0, 3.0), name="again")),
    )  # fmt: skip
    try:
        run = scenarios.run_queries(
            twins,
            scenarios.Recognizer(library.repository, config),
            [(t, library.song_of_track[t.track_id]) for t in tracks],
            dataset_dir,
            seed=5,
            per_length=4,
        )
    finally:
        library.repository.close()
    first = [r.best_votes for r in run.records["white-0dB"]]
    second = [r.best_votes for r in run.records["again"]]
    assert len(first) == len(second) == 8
    assert first != second  # independent noise, not the same draw twice


def test_run_refuses_changed_files(dataset_dir: Path, tmp_path: Path) -> None:
    copy = tmp_path / "data"
    shutil.copytree(dataset_dir, copy, ignore=shutil.ignore_patterns("work"))
    dev = next(t for t in load_manifest(copy / "tracks.csv") if t.pool == "dev")
    with (copy / dev.file).open("ab") as handle:
        handle.write(b"\0")
    code = _run(copy, tmp_path / "out", "--scenario", "EV-01", "--pool", "dev")
    assert code == cli.EXIT_DATASET
    assert not (tmp_path / "out").exists()
