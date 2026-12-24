"""Shared data types and Protocols (docs/07 sections 3 and 5)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from sonic_fingerprint import models
from sonic_fingerprint.errors import SonicFingerprintError


def _prepared(n: int = 11025, sample_rate: int = 11025) -> models.PreparedAudio:
    return models.PreparedAudio(
        samples=np.zeros(n, dtype=np.float32),
        sample_rate=sample_rate,
        source_sample_rate=44100,
        source_n_channels=2,
        scale_factor=2.0,
        source_name="clip.wav",
    )


def _fingerprint(n: int = 3) -> models.Fingerprint:
    return models.Fingerprint(
        hashes=np.arange(n, dtype=np.uint32),
        anchor_frames=np.arange(n, dtype=np.int32),
        n_peaks=2,
        duration_s=5.0,
        config_id="0123456789abcdef",
    )


def _diagnostics() -> models.MatchDiagnostics:
    return models.MatchDiagnostics(
        n_query_landmarks=0,
        n_unique_query_hashes=0,
        n_hash_hits=0,
        n_candidate_songs=0,
        best_votes=0,
        runner_up_votes=0,
        vote_ratio=0.0,
        reason="insufficient_landmarks",
        timings_ms={"lookup": 0.0, "voting": 0.0},
    )


ALL_DATACLASSES = [
    models.AudioMetadata,
    models.AudioData,
    models.PreparedAudio,
    models.Spectrogram,
    models.PeakSet,
    models.Fingerprint,
    models.AnalysisArtifacts,
    models.Song,
    models.HashHits,
    models.LibraryStats,
    models.RecognitionLogEntry,
    models.IntegrityCheck,
    models.IntegrityReport,
    models.MatchCandidate,
    models.MatchDiagnostics,
    models.RecognitionResult,
]


@pytest.mark.parametrize("cls", ALL_DATACLASSES, ids=lambda c: c.__name__)
def test_every_data_type_is_a_frozen_slotted_dataclass(cls: type) -> None:
    """docs/07 section 1: all data types are ``@dataclass(frozen=True, slots=True)``."""
    assert dataclasses.is_dataclass(cls)
    params = cls.__dataclass_params__  # type: ignore[attr-defined]
    assert params.frozen
    assert hasattr(cls, "__slots__")


def test_data_types_cannot_be_mutated() -> None:
    """Assigning to a field of a data type raises."""
    with pytest.raises(dataclasses.FrozenInstanceError):
        _prepared().scale_factor = 3.0  # type: ignore[misc]


def test_prepared_audio_duration_is_samples_over_rate() -> None:
    """``PreparedAudio.duration_s`` is ``len(samples) / sample_rate``."""
    assert _prepared(n=22050, sample_rate=11025).duration_s == pytest.approx(2.0)


def test_fingerprint_length_is_the_number_of_landmarks() -> None:
    """``len(Fingerprint)`` counts landmarks; an empty fingerprint is valid."""
    assert len(_fingerprint(3)) == 3
    assert len(_fingerprint(0)) == 0


def test_peak_set_length_is_the_number_of_peaks() -> None:
    """``len(PeakSet)`` counts peaks."""
    peaks = models.PeakSet(
        frames=np.array([1, 2], dtype=np.int32),
        bins=np.array([5, 6], dtype=np.int32),
        magnitudes_db=np.array([-1.0, -2.0], dtype=np.float32),
    )
    assert len(peaks) == 2


def test_match_status_values_and_string_equality() -> None:
    """``MatchStatus`` members are strings equal to their names (JSON-friendly)."""
    assert {s.value for s in models.MatchStatus} == {"STRONG_MATCH", "WEAK_MATCH", "NO_MATCH"}
    assert models.MatchStatus.NO_MATCH == "NO_MATCH"
    assert isinstance(models.MatchStatus.STRONG_MATCH, str)
    assert models.MatchStatus("WEAK_MATCH") is models.MatchStatus.WEAK_MATCH


def test_recognition_result_allows_no_best_candidate() -> None:
    """``best`` is ``None`` for ``NO_MATCH`` (docs/07 section 3)."""
    result = models.RecognitionResult(
        status=models.MatchStatus.NO_MATCH,
        best=None,
        candidates=(),
        diagnostics=_diagnostics(),
        query_duration_s=5.0,
        config_id="0123456789abcdef",
    )
    assert result.best is None
    assert result.candidates == ()


def test_recognition_log_entry_id_defaults_to_none() -> None:
    """An entry about to be appended has no row id yet."""
    entry = models.RecognitionLogEntry(
        queried_at="2026-12-23T00:00:00Z",
        query_label=None,
        query_duration_s=5.0,
        status="NO_MATCH",
        song_id=None,
        votes=None,
        runner_up_votes=None,
        n_query_landmarks=0,
        latency_ms=1.0,
    )
    assert entry.id is None


def test_integrity_report_holds_its_checks() -> None:
    """``IntegrityReport`` pairs an overall flag with the individual checks."""
    check = models.IntegrityCheck(name="integrity_check", passed=True, detail="ok")
    report = models.IntegrityReport(ok=True, checks=(check,))
    assert report.checks[0].name == "integrity_check"


def test_peak_set_to_records_uses_axes_and_linear_magnitude() -> None:
    """``to_records`` gives frame-centre time, bin frequency, and ``10 ** (dB / 20)``, in order."""
    spectrogram = models.Spectrogram(
        db=np.zeros((4, 3), dtype=np.float32),
        frequencies_hz=np.array([0.0, 10.0, 20.0, 30.0]),
        times_s=np.array([0.5, 1.5, 2.5]),
        sample_rate=11025,
        n_fft=1024,
        hop_length=256,
    )
    peaks = models.PeakSet(
        frames=np.array([0, 2, 2], dtype=np.int32),
        bins=np.array([3, 1, 2], dtype=np.int32),
        magnitudes_db=np.array([0.0, -20.0, -6.0], dtype=np.float32),
    )
    records = peaks.to_records(spectrogram)
    assert [(r["time"], r["frequency"]) for r in records] == [(0.5, 30.0), (2.5, 10.0), (2.5, 20.0)]
    assert [r["magnitude"] for r in records] == pytest.approx([1.0, 0.1, 10 ** (-6 / 20)])
    assert all(set(r) == {"time", "frequency", "magnitude"} for r in records)
    assert all(type(value) is float for r in records for value in r.values())


def test_methods_owned_by_later_phases_fail_loudly_not_silently() -> None:
    """Contract stubs raise ``NotImplementedError`` (never return a wrong value)."""
    with pytest.raises(NotImplementedError, match="Phase 06"):
        _fingerprint().to_bytes()
    with pytest.raises(NotImplementedError, match="Phase 06"):
        models.Fingerprint.from_bytes(b"")
    assert not issubclass(NotImplementedError, SonicFingerprintError)


def test_protocols_describe_the_documented_methods() -> None:
    """``HashIndex`` and ``SongCatalog`` declare exactly the lookup methods of docs/07 section 5."""
    assert hasattr(models.HashIndex, "lookup")
    assert hasattr(models.SongCatalog, "get_songs")
