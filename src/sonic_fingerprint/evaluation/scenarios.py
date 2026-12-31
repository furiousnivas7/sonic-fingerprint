"""Evaluation scenarios and their runner (docs/08 sections 5 and 8; docs/05 section 13).

A :class:`Scenario` is data: excerpt conditions (length plus augmentation), whether unknown
tracks are queried too, and configuration variants. :func:`run_scenario` builds a library
from a pool's ``library`` tracks for each variant, cuts seeded excerpts from the tracks,
degrades them, identifies them, and returns a JSON-ready result.

* EV-01...EV-07 measure one frozen configuration under different conditions.
* EXP-01...EXP-08 compare configuration variants one at a time (docs/05 section 13) on
  the protocol conditions: clean 5 s, 5 s at 10 dB SNR, clean 2 s, and unknown clips.
* EXP-07 sweeps the decision thresholds over the recorded votes (an ROC, no rebuild).
* EV-08 / EXP-09 grow the library (padded with labelled synthetic songs when the pool is
  too small) and compare indexed lookup with the linear scan.

Libraries are built in a work folder under the data folder and deleted afterwards. Only
library tracks are registered; unknown tracks never are (docs/08 section 6.4).
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.audio.loader import load_audio
from sonic_fingerprint.audio.preprocessing import to_mono
from sonic_fingerprint.config import EngineConfig, MatchingConfig
from sonic_fingerprint.database.repository import FingerprintRepository, LinearScanIndex
from sonic_fingerprint.engine import Recognizer
from sonic_fingerprint.errors import AudioError, ProcessingError
from sonic_fingerprint.evaluation import augment
from sonic_fingerprint.evaluation.benchmark import compare_lookups, stage_latencies
from sonic_fingerprint.evaluation.dataset import (
    Pool,
    Track,
    make_queries,
    queries_digest,
)
from sonic_fingerprint.evaluation.metrics import (
    QueryRecord,
    classify,
    latency_summary,
    posting_stats,
    record_of,
    summarize,
)
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.matching.matcher import SongVote, decide
from sonic_fingerprint.models import AudioData, AudioMetadata, Fingerprint, MatchStatus

log = logging.getLogger(__name__)

Augmentation = Literal["none", "noise", "gain", "mp3", "bandpass", "reverb", "speed"]
ParamValue = float | str | bool

QUERY_SEED = 42
"""Default seed of the query excerpts (docs/08 section 6.5)."""

EXCERPTS_PER_LENGTH = 5
"""Excerpts per track and length (docs/08 section 6.5)."""

SCALE_SIZES: tuple[int, ...] = (10, 100, 250, 500, 1000)
"""Library sizes of EV-08 / EXP-09 (docs/08 section 5)."""

FILLER_SEED_BASE = 10_000_000
"""Synthetic filler song ``i`` uses seed ``FILLER_SEED_BASE + i``: far from test seeds."""

FILLER_FALLBACK_S = 240.0
"""Filler length when the pool has no library tracks to take a median duration from."""

MIN_VOTES_GRID: tuple[int, ...] = (5, 8, 10, 12, 15, 20, 25, 30, 40, 50)
MIN_RATIO_GRID: tuple[float, ...] = (1.25, 1.5, 2.0, 3.0)
"""EXP-07 grid (docs/05 section 13). ``strong_votes`` only splits accepted results into
strong and weak, so it does not move recall or false accepts and is not swept."""

RESULT_SCHEMA_VERSION = 1
_MS_PER_S = 1000.0

MSG_UNKNOWN_SCENARIO = "unknown scenario {name!r}; choose one of {names}"
MSG_NO_LIBRARY = "pool {pool!r} has no library tracks"
MSG_BAD_SIZE = "library_size must be >= 1, got {size}"
MSG_BAD_PARAM = "condition {name!r} needs parameter {key!r}"


# ---------------------------------------------------------------------- definitions
@dataclass(frozen=True, slots=True)
class Condition:
    """One way of cutting and degrading excerpts.

    Attributes:
        name: Label used in results, e.g. ``"white-10dB"``.
        length_s: Excerpt length in seconds.
        augmentation: Which :mod:`~sonic_fingerprint.evaluation.augment` function applies.
        params: Its parameters as ``(name, value)`` pairs.
    """

    name: str
    length_s: float
    augmentation: Augmentation = "none"
    params: tuple[tuple[str, ParamValue], ...] = ()

    def param(self, key: str) -> ParamValue:
        """Return parameter ``key``; ``ValueError`` names the condition if it is missing."""
        for name, value in self.params:
            if name == key:
                return value
        raise ValueError(MSG_BAD_PARAM.format(name=self.name, key=key))


@dataclass(frozen=True, slots=True)
class Variant:
    """A configuration to compare: the baseline with some fields replaced.

    Attributes:
        label: Name in results, e.g. ``"fan_out=10"``.
        overrides: ``(section, field, value)`` triples; sections are ``audio``,
            ``fingerprint`` and ``matching``.
    """

    label: str
    overrides: tuple[tuple[str, str, Any], ...] = ()


BASELINE = Variant("baseline")


@dataclass(frozen=True, slots=True)
class Scenario:
    """An evaluation scenario (docs/08 section 5) or parameter experiment (docs/05 section 13).

    Attributes:
        id: ``"EV-01"`` ... ``"EV-08"``, ``"EXP-01"`` ... ``"EXP-09"``.
        title: One-line description.
        conditions: Excerpt conditions.
        unknown: Also query the pool's unknown tracks under every condition.
        variants: Configurations to compare; the first is the reference.
        threshold_grid: Sweep ``min_votes`` x ``min_ratio`` over the votes (EXP-07).
        scale: Grow the library and compare indexed lookup with the scan (EV-08, EXP-09).
        note: Caveat recorded in the result file.
    """

    id: str
    title: str
    conditions: tuple[Condition, ...]
    unknown: bool = False
    variants: tuple[Variant, ...] = (BASELINE,)
    threshold_grid: bool = False
    scale: bool = False
    note: str = ""


def _clean(length_s: float) -> Condition:
    return Condition(f"clean-{length_s:g}s", length_s)


def _noise(kind: str, snr_db: float, length_s: float = 5.0) -> Condition:
    label = "inf" if math.isinf(snr_db) else f"{snr_db:g}"
    return Condition(f"{kind}-{label}dB", length_s, "noise", (("kind", kind), ("snr_db", snr_db)))


def _variants(*items: tuple[str, str, Any]) -> tuple[Variant, ...]:
    """Baseline plus one variant per ``(section, field, value)``."""
    return (
        BASELINE,
        *(Variant(f"{key}={value}", ((section, key, value),)) for section, key, value in items),
    )


LENGTHS = (10.0, 5.0, 3.0, 2.0)
PROTOCOL = (_clean(5.0), _noise("white", 10.0), _clean(2.0))
"""Conditions of every parameter experiment (docs/05 section 13, protocol step 3)."""

SCENARIOS: dict[str, Scenario] = {
    s.id: s
    for s in (
        Scenario("EV-01", "Exact excerpts", tuple(_clean(x) for x in LENGTHS)),
        Scenario(
            "EV-02",
            "Additive noise",
            tuple(_noise(k, snr) for k in ("white", "pink") for snr in (math.inf, 20, 10, 5, 0)),
            unknown=True,
        ),
        Scenario(
            "EV-03",
            "Volume variation",
            (
                *(
                    Condition(f"gain{g:+g}dB", 5.0, "gain", (("gain_db", g), ("clip", False)))
                    for g in (-30.0, -20.0, -10.0, 0.0)
                ),
                Condition("gain+6dB-clipped", 5.0, "gain", (("gain_db", 6.0), ("clip", True))),
            ),
        ),
        Scenario(
            "EV-04",
            "Codec",
            tuple(
                Condition(f"mp3-{k}kbps", 5.0, "mp3", (("bitrate_kbps", float(k)),))
                for k in (128, 64)
            ),
            note="MP3 needs ffmpeg; excerpts are encoded at the track's own sample rate.",
        ),
        Scenario(
            "EV-05",
            "Playback conditions",
            (
                Condition("phone-band", 5.0, "bandpass", (("low_hz", 300.0), ("high_hz", 3400.0))),
                *(
                    Condition(f"reverb-{rt:g}s", 5.0, "reverb", (("rt60_s", rt),))
                    for rt in (0.3, 0.6)
                ),
            ),
        ),
        Scenario(
            "EV-06",
            "Unknown recordings",
            tuple(_clean(x) for x in LENGTHS),
            unknown=True,
            threshold_grid=True,
            note="False-accept rate is reported per length and over all lengths.",
        ),
        Scenario(
            "EV-07",
            "Speed change (limitation)",
            tuple(
                Condition(f"speed{(f - 1) * 100:+g}%", 5.0, "speed", (("factor", f),))
                for f in (0.95, 0.98, 0.99, 1.01, 1.02, 1.05)
            ),
            note="Expected to fail at larger shifts; it characterises a known weakness.",
        ),
        Scenario(
            "EV-08",
            "Scale and index",
            (_clean(5.0),),
            unknown=True,
            scale=True,
            note="Libraries larger than the pool are padded with labelled synthetic songs.",
        ),
        Scenario(
            "EXP-01",
            "Canonical sample rate",
            PROTOCOL,
            unknown=True,
            variants=(
                BASELINE,
                Variant(
                    "sample_rate=8000",
                    (("fingerprint", "sample_rate", 8000), ("fingerprint", "peak_max_hz", 3600.0)),
                ),
                Variant(
                    "sample_rate=22050",
                    (
                        ("fingerprint", "sample_rate", 22050),
                        ("fingerprint", "peak_max_hz", 9922.5),
                    ),
                ),
            ),
        ),
        Scenario(
            "EXP-02",
            "STFT resolution",
            PROTOCOL,
            unknown=True,
            variants=(
                BASELINE,
                Variant(
                    "n_fft=512", (("fingerprint", "n_fft", 512), ("fingerprint", "hop_length", 128))
                ),
                Variant(
                    "n_fft=2048",
                    (
                        ("fingerprint", "n_fft", 2048),
                        ("fingerprint", "hop_length", 512),
                        ("fingerprint", "freq_bits", 10),  # P-17 is derived: max_bin 928 < 1024
                    ),
                ),
                Variant("hop_length=512", (("fingerprint", "hop_length", 512),)),
                Variant("hop_length=128", (("fingerprint", "hop_length", 128),)),
            ),
        ),
        Scenario(
            "EXP-03",
            "Peak picking",
            PROTOCOL,
            unknown=True,
            variants=(
                BASELINE,
                *(
                    Variant(
                        f"neighbourhood={b}x{f}",
                        (
                            ("fingerprint", "peak_neighborhood_bins", b),
                            ("fingerprint", "peak_neighborhood_frames", f),
                        ),
                    )
                    for b, f in ((11, 21), (21, 21), (31, 61))
                ),
                *_variants(
                    ("fingerprint", "peak_floor_db", -40.0),
                    ("fingerprint", "peak_floor_db", -60.0),
                    ("fingerprint", "max_peaks_per_second", 15),
                    ("fingerprint", "max_peaks_per_second", 40),
                )[1:],
            ),
        ),
        Scenario(
            "EXP-04",
            "Landmark pairing",
            PROTOCOL,
            unknown=True,
            variants=_variants(
                ("fingerprint", "fan_out", 3),
                ("fingerprint", "fan_out", 10),
                ("fingerprint", "fan_out", 15),
                ("fingerprint", "target_dt_max_frames", 63),
            ),
        ),
        Scenario(
            "EXP-05",
            "Hash quantisation",
            PROTOCOL,
            unknown=True,
            variants=(
                BASELINE,
                *(
                    Variant(
                        f"freq_quant_bins={fq},dt_quant_frames={dq}",
                        (
                            ("fingerprint", "freq_quant_bins", fq),
                            ("fingerprint", "dt_quant_frames", dq),
                        ),
                    )
                    for fq, dq in ((2, 1), (4, 1), (1, 2), (2, 2), (4, 2))
                ),
            ),
        ),
        Scenario(
            "EXP-06",
            "Offset tolerance",
            PROTOCOL,
            unknown=True,
            variants=_variants(
                ("matching", "offset_tolerance_frames", 0),
                ("matching", "offset_tolerance_frames", 2),
            ),
        ),
        Scenario(
            "EXP-07",
            "Decision thresholds",
            PROTOCOL,
            unknown=True,
            threshold_grid=True,
            note="ROC per library size: run once per --library-size (100, 250, 500).",
        ),
        Scenario(
            "EXP-08",
            "Pre-filtering",
            PROTOCOL,
            unknown=True,
            variants=_variants(("fingerprint", "highpass_hz", 100.0)),
            note="Spectral whitening is not implemented in the pipeline and is not compared.",
        ),
        Scenario(
            "EXP-09",
            "Scaling and index benefit",
            (_clean(5.0),),
            unknown=True,
            scale=True,
            note="Libraries larger than the pool are padded with labelled synthetic songs.",
        ),
    )
}


def get_scenario(name: str) -> Scenario:
    """Look a scenario up by id; ``ValueError`` lists the valid ids."""
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(MSG_UNKNOWN_SCENARIO.format(name=name, names=sorted(SCENARIOS))) from None


def configure(base: EngineConfig, variant: Variant) -> EngineConfig:
    """Apply a variant's overrides to ``base`` (the config classes validate the result)."""
    sections: dict[str, dict[str, Any]] = {}
    for section, key, value in variant.overrides:
        sections.setdefault(section, {})[key] = value
    config = base
    for section, values in sections.items():
        config = dataclasses.replace(
            config, **{section: dataclasses.replace(getattr(config, section), **values)}
        )
    return config


# ---------------------------------------------------------------------- conditions
def apply_condition(
    condition: Condition, excerpt: npt.NDArray[np.float32], sr: int, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Degrade one excerpt as ``condition`` says.

    Args:
        condition: The condition.
        excerpt: Mono excerpt at ``sr``.
        sr: Its sample rate.
        rng: Source of randomness (noise, reverb).

    Returns:
        New ``float32`` array.
    """
    kind = condition.augmentation
    if kind == "noise":
        snr = float(condition.param("snr_db"))
        noise_kind = str(condition.param("kind"))
        return augment.add_noise(excerpt, snr, noise_kind, rng)  # type: ignore[arg-type]
    if kind == "gain":
        clip = bool(condition.param("clip"))
        return augment.apply_gain(excerpt, float(condition.param("gain_db")), clip=clip)
    if kind == "mp3":
        return augment.reencode_mp3(excerpt, sr, int(condition.param("bitrate_kbps")))
    if kind == "bandpass":
        low, high = float(condition.param("low_hz")), float(condition.param("high_hz"))
        return augment.bandpass(excerpt, sr, low, high)
    if kind == "reverb":
        return augment.reverb(excerpt, sr, float(condition.param("rt60_s")), rng)
    if kind == "speed":
        return augment.speed_change(excerpt, float(condition.param("factor")))
    return np.array(excerpt, dtype=np.float32)


def audio_from_array(samples: npt.ArrayLike, sample_rate: int, name: str) -> AudioData:
    """Wrap a mono array as read-only ``AudioData``, as ``load_audio`` would return it."""
    data = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1, 1)
    data.flags.writeable = False
    n = data.shape[0]
    metadata = AudioMetadata(
        format="WAV",
        subtype="FLOAT",
        sample_rate=sample_rate,
        n_channels=1,
        n_samples=n,
        duration_s=n / sample_rate,
        file_size_bytes=data.nbytes,
        content_sha256=hashlib.sha256(data.tobytes()).hexdigest(),
        source_name=name,
    )
    return AudioData(samples=data, sample_rate=sample_rate, metadata=metadata)


# ---------------------------------------------------------------------- libraries
@dataclass(slots=True)
class Library:
    """A library built for one run.

    Attributes:
        repository: The open library.
        song_of_track: ``track_id`` to song id, for registered pool tracks.
        failed: ``track_id`` to the reason it could not be registered.
        n_filler: Synthetic filler songs added to reach the requested size.
        register_ms: Milliseconds to fingerprint and store each song.
        hashes: Hash of every stored row, for posting statistics.
        song_ids: Song id of every stored row.
    """

    repository: FingerprintRepository
    song_of_track: dict[str, int] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    n_filler: int = 0
    register_ms: list[float] = field(default_factory=list)
    hashes: list[npt.NDArray[np.uint32]] = field(default_factory=list)
    song_ids: list[npt.NDArray[np.int64]] = field(default_factory=list)


def build_library(
    tracks: Sequence[Track],
    data_dir: Path,
    db_path: Path,
    config: EngineConfig,
    size: int | None = None,
) -> Library:
    """Register ``tracks`` (and synthetic filler up to ``size``) into a new library.

    Fingerprints are stored with the repository directly, so their rows are at hand for
    posting statistics. A track that cannot be loaded or gives fewer than
    ``library.min_reference_landmarks`` landmarks is recorded in ``failed`` and left out.

    Args:
        tracks: Library tracks, in the order to register.
        data_dir: Folder the tracks' ``file`` paths are relative to.
        db_path: New library file.
        config: Engine configuration.
        size: Library size; ``None`` registers exactly ``tracks``. A smaller size takes
            the first ``size`` tracks; a larger one adds labelled synthetic songs.

    Returns:
        The open library; the caller closes ``library.repository``.
    """
    if size is not None and size < 1:
        raise ValueError(MSG_BAD_SIZE.format(size=size))
    chosen = list(tracks if size is None else tracks[:size])
    repository = FingerprintRepository.open(db_path, config.fingerprint, config.library)
    library = Library(repository)
    generator = FingerprintGenerator(config.fingerprint, config.audio)
    minimum = config.library.min_reference_landmarks
    for track in chosen:
        started = time.perf_counter()
        try:
            audio = load_audio(data_dir / track.file, config.audio)
            fingerprint = generator.generate(audio)
        except (AudioError, ProcessingError) as exc:
            library.failed[track.track_id] = str(exc)
            continue
        if len(fingerprint) < minimum:
            library.failed[track.track_id] = f"{len(fingerprint)} landmarks < {minimum}"
            continue
        song = repository.add_song(
            title=track.title,
            artist=track.artist,
            file_path=track.file,
            duration_s=audio.metadata.duration_s,
            content_sha256=audio.metadata.content_sha256,
            fingerprint=fingerprint,
        )
        _keep_rows(library, song.id, fingerprint, started)
        library.song_of_track[track.track_id] = song.id
    if size is not None and size > len(chosen):
        durations = [t.duration_s for t in tracks]
        seconds = float(np.median(durations)) if durations else FILLER_FALLBACK_S
        for i in range(size - len(chosen)):
            started = time.perf_counter()
            samples = make_song(FILLER_SEED_BASE + i, seconds, config.fingerprint.sample_rate)
            audio = audio_from_array(samples, config.fingerprint.sample_rate, f"filler-{i}")
            fingerprint = generator.generate(audio)
            song = repository.add_song(
                title=f"synthetic filler {i}",
                artist="(generated)",
                file_path=None,
                duration_s=audio.metadata.duration_s,
                content_sha256=audio.metadata.content_sha256,
                fingerprint=fingerprint,
            )
            _keep_rows(library, song.id, fingerprint, started)
            library.n_filler += 1
    return library


def _keep_rows(library: Library, song_id: int, fingerprint: Fingerprint, started: float) -> None:
    library.register_ms.append((time.perf_counter() - started) * _MS_PER_S)
    library.hashes.append(np.asarray(fingerprint.hashes))
    library.song_ids.append(np.full(len(fingerprint), song_id, dtype=np.int64))


def library_summary(library: Library) -> dict[str, Any]:
    """Size, failures, registration time and posting statistics of a built library."""
    stats = library.repository.stats()
    summary: dict[str, Any] = {
        "n_songs": stats.n_songs,
        "n_pool_tracks": len(library.song_of_track),
        "n_filler": library.n_filler,
        "n_fingerprints": stats.n_fingerprints,
        "registration_failed": dict(sorted(library.failed.items())),
    }
    if library.hashes:
        rows = posting_stats(np.concatenate(library.hashes), np.concatenate(library.song_ids))
        summary["posting_stats"] = dataclasses.asdict(rows)
    return summary


# ---------------------------------------------------------------------- queries
@dataclass(slots=True)
class QueryRun:
    """Records of one variant, by condition.

    Attributes:
        records: Condition name to its query records.
        input_rejected: Condition name to excerpts the engine refused (silent, too short).
        skipped: Excerpts that could not be drawn (``make_queries``).
        digests: Query-plan digest of every queried track, in order.
        hashes: Distinct query hashes of each clean known query (scale runs only).
    """

    records: dict[str, list[QueryRecord]] = field(default_factory=dict)
    input_rejected: dict[str, int] = field(default_factory=dict)
    skipped: int = 0
    digests: list[str] = field(default_factory=list)
    hashes: list[npt.NDArray[np.int64]] = field(default_factory=list)


def run_queries(
    scenario: Scenario,
    recognizer: Recognizer,
    queried: Sequence[tuple[Track, int | None]],
    data_dir: Path,
    *,
    seed: int,
    per_length: int,
    keep_hashes: bool = False,
) -> QueryRun:
    """Cut, degrade and identify the excerpts of every queried track.

    Args:
        scenario: The scenario (its conditions).
        recognizer: Engine over the built library.
        queried: ``(track, song id)`` pairs; song id ``None`` for unknown tracks.
        data_dir: Folder of the audio files.
        seed: Query seed.
        per_length: Excerpts per track and length.
        keep_hashes: Also keep each query's distinct hashes (for the lookup comparison).

    Returns:
        The records.
    """
    config = recognizer.config
    lengths = sorted({c.length_s for c in scenario.conditions}, reverse=True)
    run = QueryRun(records={c.name: [] for c in scenario.conditions})
    run.input_rejected = dict.fromkeys(run.records, 0)
    generator = FingerprintGenerator(config.fingerprint, config.audio) if keep_hashes else None
    frames_per_second = config.fingerprint.sample_rate / config.fingerprint.hop_length
    for track, song_id in queried:
        try:
            decoded = load_audio(data_dir / track.file, config.audio)
        except AudioError as exc:
            log.warning("cannot query %s: %s", track.track_id, exc)
            continue
        mono = to_mono(decoded.samples)
        rate = decoded.sample_rate
        plan = make_queries(track.track_id, mono, rate, lengths, per_length, seed)
        run.digests.append(queries_digest(plan.queries))
        run.skipped += len(plan.skipped)
        for index, condition in enumerate(scenario.conditions):
            for query in plan.queries:
                if query.length_s != condition.length_s:
                    continue
                start = query.start_sample
                excerpt = mono[start : start + round(query.length_s * rate)]
                rng = np.random.default_rng([query.seed, index])
                signal = apply_condition(condition, excerpt, rate, rng)
                audio = audio_from_array(signal, rate, f"{track.track_id}@{start}")
                try:
                    result = recognizer.identify_audio(audio)
                except (AudioError, ProcessingError):
                    run.input_rejected[condition.name] += 1
                    continue
                true_offset = None if song_id is None else start / rate * frames_per_second
                run.records[condition.name].append(record_of(result, song_id, true_offset))
                if (
                    generator is not None
                    and song_id is not None
                    and condition.augmentation == "none"
                ):
                    hashes = np.unique(generator.generate(audio).hashes).astype(np.int64)
                    run.hashes.append(hashes)
    return run


def accepts(record: QueryRecord, min_votes: int, min_ratio: float, strong_votes: int) -> bool:
    """Whether the docs/05 section 10.2 rule accepts ``record`` at other thresholds.

    Re-applies :func:`~sonic_fingerprint.matching.matcher.decide` to the recorded best and
    runner-up votes, so the sweep uses exactly the engine's rule.
    """
    ranked = [
        SongVote(song_id, votes, 0, 0)
        for song_id, votes in zip(
            record.candidate_ids[:2], (record.best_votes, record.runner_up_votes), strict=False
        )
    ]
    matching = MatchingConfig(
        min_votes=min_votes, strong_votes=max(strong_votes, min_votes), min_ratio=min_ratio
    )
    status, _ = decide(record.n_query_landmarks, ranked, matching)
    return status is not MatchStatus.NO_MATCH


def threshold_grid(records: Sequence[QueryRecord], strong_votes: int) -> list[dict[str, Any]]:
    """Recall and false-accept rate at each ``(min_votes, min_ratio)`` (EXP-07 ROC points)."""
    points: list[dict[str, Any]] = []
    for min_votes in MIN_VOTES_GRID:
        for min_ratio in MIN_RATIO_GRID:
            rethresholded = []
            for record in records:
                keep = accepts(record, min_votes, min_ratio, strong_votes)
                best = record.candidate_ids[0] if keep and record.candidate_ids else None
                rethresholded.append(dataclasses.replace(record, best_song_id=best))
            summary = summarize(rethresholded)
            points.append(
                {
                    "min_votes": min_votes,
                    "min_ratio": min_ratio,
                    "recall": _jsonable(summary.recall),
                    "false_accept_rate": _jsonable(summary.false_accept_rate),
                    "misidentification_rate": _jsonable(summary.misidentification_rate),
                }
            )
    return points


# ---------------------------------------------------------------------- runner
@contextmanager
def _work_folder(data_dir: Path, keep: bool) -> Iterator[Path]:
    """A fresh folder under ``<data_dir>/work`` for this run's libraries."""
    root = data_dir / "work"
    root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    folder = root / f"run-{stamp}-{time.perf_counter_ns() % 1_000_000:06d}"
    folder.mkdir()
    try:
        yield folder
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)


def run_scenario(
    scenario: Scenario,
    tracks: Sequence[Track],
    data_dir: str | Path,
    pool: Pool,
    base_config: EngineConfig,
    *,
    seed: int = QUERY_SEED,
    per_length: int = EXCERPTS_PER_LENGTH,
    library_size: int | None = None,
    max_unknown: int | None = None,
    sizes: Sequence[int] = SCALE_SIZES,
    keep_libraries: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run a scenario on one pool and return its result.

    The result has the docs/08 section 8 layout minus the provenance the caller adds (git
    state, time, environment, manifest digest).

    Args:
        scenario: What to run.
        tracks: Every manifest track; only ``pool`` is used.
        data_dir: Folder of the audio files; libraries are built under ``work/`` in it.
        pool: ``"dev"`` or ``"test"``.
        base_config: The reference configuration (variants change it).
        seed: Query seed.
        per_length: Excerpts per track and length.
        library_size: Library size; ``None`` uses every library track of the pool.
        max_unknown: Query at most this many unknown tracks; ``None`` uses all.
        sizes: Library sizes of a scale scenario.
        keep_libraries: Keep the built libraries in the work folder.
        progress: Called with a short message per step.

    Returns:
        JSON-ready dictionary.

    Raises:
        ValueError: The pool has no library tracks.
    """
    folder = Path(data_dir)
    in_pool = sorted((t for t in tracks if t.pool == pool), key=lambda t: t.track_id)
    library_tracks = [t for t in in_pool if t.role == "library"]
    unknown_tracks = [t for t in in_pool if t.role == "unknown"][:max_unknown]
    if not library_tracks:
        raise ValueError(MSG_NO_LIBRARY.format(pool=pool))
    say = progress or (lambda message: log.info("%s", message))
    variants_out: list[dict[str, Any]] = []
    with _work_folder(folder, keep_libraries) as work:
        if scenario.scale:
            for size in sizes:
                say(f"{scenario.id}: library of {size} songs")
                variants_out.append(
                    _run_variant(
                        scenario, BASELINE, base_config, library_tracks, unknown_tracks,
                        folder, work, seed, per_length, size, keep_hashes=True,
                    )
                )  # fmt: skip
        else:
            for variant in scenario.variants:
                say(f"{scenario.id}: {variant.label}")
                variants_out.append(
                    _run_variant(
                        scenario, variant, base_config, library_tracks, unknown_tracks,
                        folder, work, seed, per_length, library_size, keep_hashes=False,
                    )
                )  # fmt: skip
    reference = variants_out[0]
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "scenario": scenario.id,
        "title": scenario.title,
        "note": scenario.note,
        "pool": pool,
        "seed": seed,
        "per_length": per_length,
        "fingerprint_config": reference["fingerprint_config"],
        "fingerprint_config_id": reference["fingerprint_config_id"],
        "matching_config": reference["matching_config"],
        "dataset": {
            "n_library": len(library_tracks),
            "n_unknown": len(unknown_tracks),
            "library_size": library_size,
        },
        "results": reference["results"],
        "input_rejected": sum(reference["input_rejected"].values()),
        "variants": variants_out,
    }


def _run_variant(
    scenario: Scenario,
    variant: Variant,
    base_config: EngineConfig,
    library_tracks: Sequence[Track],
    unknown_tracks: Sequence[Track],
    data_dir: Path,
    work: Path,
    seed: int,
    per_length: int,
    size: int | None,
    *,
    keep_hashes: bool,
) -> dict[str, Any]:
    """Build one library, query it, and summarise."""
    config = configure(base_config, variant)
    db_path = work / f"{variant.label.replace('=', '-').replace(',', '_')}-{size or 'all'}.sqlite3"
    library = build_library(library_tracks, data_dir, db_path, config, size)
    try:
        recognizer = Recognizer(library.repository, config)
        queried: list[tuple[Track, int | None]] = [
            (t, library.song_of_track[t.track_id])
            for t in library_tracks
            if t.track_id in library.song_of_track
        ]
        if scenario.unknown:
            queried.extend((t, None) for t in unknown_tracks)
        run = run_queries(
            scenario, recognizer, queried, data_dir,
            seed=seed, per_length=per_length, keep_hashes=keep_hashes,
        )  # fmt: skip
        everything = [r for records in run.records.values() for r in records]
        out: dict[str, Any] = {
            "label": variant.label,
            "overrides": [list(o) for o in variant.overrides],
            "library_size": size,
            "fingerprint_config": dataclasses.asdict(config.fingerprint),
            "fingerprint_config_id": config.fingerprint.config_id,
            "matching_config": dataclasses.asdict(config.matching),
            "library": library_summary(library),
            "results": {
                **{name: _summary(records) for name, records in run.records.items()},
                "all": _summary(everything),
            },
            "input_rejected": run.input_rejected,
            "skipped_queries": run.skipped,
            "queries_sha256": hashlib.sha256("".join(run.digests).encode()).hexdigest(),
            "latency_ms": {
                stage: dataclasses.asdict(summary)
                for stage, summary in stage_latencies([r.timings_ms for r in everything]).items()
            },
        }
        if library.register_ms:
            out["latency_ms"]["register"] = dataclasses.asdict(latency_summary(library.register_ms))
        if scenario.threshold_grid:
            out["threshold_grid"] = threshold_grid(everything, config.matching.strong_votes)
        if keep_hashes and run.hashes:
            parity = compare_lookups(
                library.repository, LinearScanIndex(library.repository), run.hashes
            )
            out["lookup"] = {
                "n_queries": parity.n_queries,
                "n_mismatched": parity.n_mismatched,
                "indexed_ms": dataclasses.asdict(parity.indexed_ms),
                "linear_ms": dataclasses.asdict(parity.linear_ms),
                "speedup": parity.speedup,
            }
            out["db_size_bytes"] = library.repository.stats().db_size_bytes
        return out
    finally:
        library.repository.close()


def _summary(records: Sequence[QueryRecord]) -> dict[str, Any]:
    summary = summarize(records)
    out: dict[str, Any] = {}
    for item in dataclasses.fields(summary):
        out[item.name] = _jsonable(getattr(summary, item.name))
    out["outcome_by_status"] = _status_counts(records)
    return out


def _status_counts(records: Sequence[QueryRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        key = f"{classify(record).value}:{record.status.value}"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return value


TIMING_KEYS = frozenset({"latency_ms", "lookup", "db_size_bytes"})
"""Result keys that hold timings or sizes on disk; everything else must reproduce exactly."""


def accuracy_view(result: Mapping[str, Any]) -> Any:
    """The result without timing keys and provenance, for the reproducibility check."""
    provenance = {"git_sha", "dirty", "created_at", "environment"}

    def strip(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: strip(v) for k, v in value.items() if k not in TIMING_KEYS | provenance}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return strip(result)
