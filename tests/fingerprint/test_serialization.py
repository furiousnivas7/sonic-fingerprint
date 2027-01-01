"""Tests for ``Fingerprint.to_bytes``/``from_bytes`` (docs/08 section 9.6, T-FP-11; docs/05 §8).

Malformed archives are built with ``numpy.savez`` directly, one defect at a time, from the
entries of a valid fingerprint.
"""

from __future__ import annotations

import io
import zipfile
from typing import Any

import numpy as np
import pytest
from candidate_config import CANDIDATE_FINGERPRINT

from sonic_fingerprint.config import AudioConfig
from sonic_fingerprint.errors import SerializationError
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.models import FINGERPRINT_ENTRIES, Fingerprint

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)

UNPICKLED: list[str] = []  # records any unpickling of _Payload; must stay empty


def _record_unpickling() -> str:
    UNPICKLED.append("unpickled")
    return "payload"


class _Payload:
    """An object whose unpickling would be visible: it calls ``_record_unpickling``."""

    def __reduce__(self) -> tuple[Any, tuple[()]]:
        return (_record_unpickling, ())


def _small() -> Fingerprint:
    return Fingerprint(
        hashes=np.array([9, 3, 7], dtype=np.uint32),
        anchor_frames=np.array([0, 4, 4], dtype=np.int32),
        n_peaks=5,
        duration_s=2.5,
        config_id="0123456789abcdef",
    )


def _entries(fp: Fingerprint) -> dict[str, Any]:
    return {
        "format_version": np.int64(1),
        "hashes": fp.hashes,
        "anchor_frames": fp.anchor_frames,
        "n_peaks": np.int64(fp.n_peaks),
        "duration_s": np.float64(fp.duration_s),
        "config_id": np.str_(fp.config_id),
    }


def _archive(**changes: Any) -> bytes:
    """A serialised ``_small()`` with entries replaced, or removed when set to ``None``."""
    entries = {**_entries(_small()), **changes}
    buffer = io.BytesIO()
    np.savez(buffer, **{k: v for k, v in entries.items() if v is not None})
    return buffer.getvalue()


def _assert_identical(a: Fingerprint, b: Fingerprint) -> None:
    assert a.hashes.dtype == b.hashes.dtype == np.uint32
    assert a.anchor_frames.dtype == b.anchor_frames.dtype == np.int32
    assert a.hashes.tobytes() == b.hashes.tobytes()
    assert a.anchor_frames.tobytes() == b.anchor_frames.tobytes()
    assert (a.n_peaks, a.duration_s, a.config_id) == (b.n_peaks, b.duration_s, b.config_id)


# -------------------------------------------------------------------- round trip
def test_t_fp_11_round_trip_of_a_real_fingerprint_is_bit_exact(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-FP-11: a generated fingerprint reads back bit-exactly."""
    audio = audio_data(make_song(0, 15.0, FP.sample_rate))
    fp = FingerprintGenerator(FP, AudioConfig()).generate(audio)
    assert len(fp) > 0
    _assert_identical(Fingerprint.from_bytes(fp.to_bytes()), fp)


def test_t_fp_11_round_trip_of_an_empty_fingerprint() -> None:
    """T-FP-11: zero landmarks round-trip too."""
    empty = Fingerprint(np.zeros(0, np.uint32), np.zeros(0, np.int32), 0, 1.5, "abc")
    _assert_identical(Fingerprint.from_bytes(empty.to_bytes()), empty)


def test_archive_holds_exactly_the_documented_entries_uncompressed() -> None:
    """docs/05 section 8: six ``.npy`` entries, stored without compression."""
    with zipfile.ZipFile(io.BytesIO(_small().to_bytes())) as archive:
        infos = archive.infolist()
    assert {i.filename.removesuffix(".npy") for i in infos} == FINGERPRINT_ENTRIES
    assert all(i.compress_type == zipfile.ZIP_STORED for i in infos)


def test_archive_reads_without_pickle() -> None:
    """Every entry loads with ``allow_pickle=False``: there are no object arrays."""
    with np.load(io.BytesIO(_small().to_bytes()), allow_pickle=False) as archive:
        kinds = {name: archive[name].dtype.kind for name in archive.files}
    assert "O" not in kinds.values()


def test_loaded_arrays_are_read_only() -> None:
    """``from_bytes`` returns read-only arrays (docs/07 section 1)."""
    loaded = Fingerprint.from_bytes(_small().to_bytes())
    assert not loaded.hashes.flags.writeable
    assert not loaded.anchor_frames.flags.writeable


# ---------------------------------------------------------------------- rejection
def test_t_fp_11_unknown_format_version_is_rejected() -> None:
    """T-FP-11: a version this code does not read raises ``SerializationError``."""
    with pytest.raises(SerializationError, match="format_version 2"):
        Fingerprint.from_bytes(_archive(format_version=np.int64(2)))


@pytest.mark.parametrize("name", sorted(FINGERPRINT_ENTRIES))
def test_t_fp_11_missing_entry_is_rejected(name: str) -> None:
    """T-FP-11: each missing entry raises ``SerializationError`` naming it."""
    with pytest.raises(SerializationError, match=f"missing entries \\['{name}'\\]"):
        Fingerprint.from_bytes(_archive(**{name: None}))


def test_extra_entry_is_rejected() -> None:
    """An entry the format does not define is an error, not ignored."""
    with pytest.raises(SerializationError, match="extra entries \\['note'\\]"):
        Fingerprint.from_bytes(_archive(note=np.int64(1)))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hashes": np.array([9, 3, 7], dtype=np.int64)}, "hashes has dtype int64"),
        ({"hashes": np.array([[9, 3, 7]], dtype=np.uint32)}, "hashes has dtype uint32 and shape"),
        ({"anchor_frames": np.array([0, 4, 4], dtype=np.int64)}, "anchor_frames has dtype"),
        ({"format_version": np.float64(1.0)}, "format_version has dtype"),
        ({"n_peaks": np.array([5])}, "n_peaks has dtype"),
        ({"duration_s": np.int64(2)}, "duration_s has dtype"),
        ({"config_id": np.int64(3)}, "config_id has dtype"),
    ],
    ids=[
        "hash-dtype",
        "hash-2d",
        "frame-dtype",
        "version-float",
        "peaks-1d",
        "duration-int",
        "id-int",
    ],
)
def test_wrong_dtype_or_shape_is_rejected(changes: dict[str, Any], message: str) -> None:
    """Entries must have the documented dtype and shape; nothing is converted silently."""
    with pytest.raises(SerializationError, match=message):
        Fingerprint.from_bytes(_archive(**changes))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hashes": np.array([9, 3], dtype=np.uint32)}, "2 hashes but 3 anchor frames"),
        ({"anchor_frames": np.array([4, 0, 4], dtype=np.int32)}, "not sorted and unique"),
        ({"hashes": np.array([9, 7, 7], dtype=np.uint32)}, "not sorted and unique"),
        ({"hashes": np.array([9, 3, 2**31], dtype=np.uint32)}, "not below 2\\*\\*31"),
        ({"anchor_frames": np.array([-1, 4, 4], dtype=np.int32)}, "anchor frame is negative"),
        ({"n_peaks": np.int64(-1)}, "n_peaks is -1"),
        ({"duration_s": np.float64("nan")}, "duration_s is nan"),
        ({"duration_s": np.float64(-1.0)}, "duration_s is -1.0"),
    ],
    ids=[
        "lengths",
        "unsorted",
        "duplicate",
        "hash-too-big",
        "negative-frame",
        "n-peaks",
        "nan-duration",
        "negative-duration",
    ],
)
def test_broken_invariants_are_rejected(changes: dict[str, Any], message: str) -> None:
    """The docs/05 section 8 invariants are checked on load."""
    with pytest.raises(SerializationError, match=message):
        Fingerprint.from_bytes(_archive(**changes))


@pytest.mark.parametrize(
    "data",
    [b"", b"not an archive", b"PK\x03\x04truncated", _small().to_bytes()[:60]],
    ids=["empty", "text", "bad-zip", "truncated"],
)
def test_bytes_that_are_not_an_archive_are_rejected(data: bytes) -> None:
    """Anything that is not a readable ``.npz`` archive raises ``SerializationError``."""
    with pytest.raises(SerializationError, match="not a valid serialised fingerprint"):
        Fingerprint.from_bytes(data)


def test_a_bare_npy_array_is_rejected() -> None:
    """A single ``.npy`` array is not an archive."""
    buffer = io.BytesIO()
    np.save(buffer, np.arange(3))
    with pytest.raises(SerializationError, match=r"not an \.npz archive"):
        Fingerprint.from_bytes(buffer.getvalue())


def test_pickled_entries_are_refused_without_being_unpickled() -> None:
    """An object-array entry raises ``SerializationError`` and its pickle never runs."""
    UNPICKLED.clear()
    payload = np.empty(3, dtype=object)
    payload[:] = [_Payload(), _Payload(), _Payload()]
    with pytest.raises(SerializationError, match="allow_pickle"):
        Fingerprint.from_bytes(_archive(hashes=payload))
    assert UNPICKLED == []
