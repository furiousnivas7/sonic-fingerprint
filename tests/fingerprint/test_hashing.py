"""Tests for ``fingerprint.hashing`` (docs/08 §9.6, T-FP-01..09 and 17; docs/05 sections 6-7).

The reference for ``generate_landmarks`` is the loop of docs/05 section 6.2, written out
here in plain Python (``_reference_landmarks``); the vectorised implementation must give
exactly its output.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Iterable

import numpy as np
import numpy.typing as npt
import pytest
from candidate_config import CANDIDATE_FINGERPRINT

from sonic_fingerprint.config import MAX_HASH_BITS, FingerprintConfig
from sonic_fingerprint.errors import ConfigurationError, FingerprintError
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.hashing import (
    generate_landmarks,
    pack_hash,
    pack_hashes,
    unpack_hash,
)
from sonic_fingerprint.models import PeakSet, PreparedAudio
from sonic_fingerprint.signal_processing.peaks import detect_peaks
from sonic_fingerprint.signal_processing.stft import compute_spectrogram

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)
F_MAX = 2**FP.freq_bits - 1  # 511
D_MAX = 2**FP.dt_bits - 1  # 127
QUANTISED = dataclasses.replace(FP, freq_quant_bins=4, dt_quant_frames=3)

Cell = tuple[int, int]  # (frame, bin)


# ----------------------------------------------------------------------------- helpers
def _peaks(cells: Iterable[Cell]) -> PeakSet:
    """A ``PeakSet`` of the given ``(frame, bin)`` cells, sorted as ``detect_peaks`` sorts."""
    ordered = sorted(set(cells))
    frames = np.array([c[0] for c in ordered], dtype=np.int32)
    bins = np.array([c[1] for c in ordered], dtype=np.int32)
    return PeakSet(frames, bins, np.full(len(ordered), -10.0, dtype=np.float32))


def _song_peaks(seed: int, duration_s: float = 20.0) -> PeakSet:
    x = make_song(seed, duration_s, FP.sample_rate)
    samples = (x / np.max(np.abs(x))).astype(np.float32)
    samples.flags.writeable = False
    prepared = PreparedAudio(samples, FP.sample_rate, FP.sample_rate, 1, 1.0, "synthetic")
    return detect_peaks(compute_spectrogram(prepared, FP), FP)


def _reference_landmarks(peaks: PeakSet, config: FingerprintConfig) -> list[tuple[int, int]]:
    """The docs/05 section 6.2 loop: sorted unique ``(anchor_frame, hash)`` pairs."""
    k, b = peaks.frames.tolist(), peaks.bins.tolist()
    pairs = set()
    for i in range(len(k)):
        zone = [j for j in range(len(k)) if config.target_dt_min_frames <= k[j] - k[i]]
        zone = [j for j in zone if k[j] - k[i] <= config.target_dt_max_frames]
        for j in zone[: config.fan_out]:  # zone is in PeakSet order: earliest, then lower bin
            pairs.add((k[i], pack_hash(b[i], b[j], k[j] - k[i], config)))
    return sorted(pairs)


def _as_pairs(
    hashes: npt.NDArray[np.uint32], frames: npt.NDArray[np.int32]
) -> list[tuple[int, int]]:
    return list(zip(frames.tolist(), hashes.tolist(), strict=True))


# ------------------------------------------------------------------- pack / unpack
def test_t_fp_04_worked_example() -> None:
    """T-FP-04: docs/05 section 7.3, ``(93, 186, 17) -> 6 118 673 (0x5D5D11)``."""
    assert pack_hash(93, 186, 17, FP) == 6_118_673 == 0x5D5D11
    assert unpack_hash(6_118_673, FP) == (93, 186, 17)


def test_t_fp_01_round_trip_over_boundary_values() -> None:
    """T-FP-01: every combination of the field boundaries round-trips."""
    for f1 in (0, 1, F_MAX - 1, F_MAX):
        for f2 in (0, 1, F_MAX - 1, F_MAX):
            for dt in (0, 1, D_MAX - 1, D_MAX):
                assert unpack_hash(pack_hash(f1, f2, dt, FP), FP) == (f1, f2, dt)


def test_t_fp_01_round_trip_over_random_values() -> None:
    """T-FP-01: random in-range triples round-trip, and distinct triples give distinct hashes."""
    rng = np.random.default_rng(6)
    triples = {
        (int(a), int(b), int(c))
        for a, b, c in zip(
            rng.integers(0, F_MAX + 1, 2000),
            rng.integers(0, F_MAX + 1, 2000),
            rng.integers(0, D_MAX + 1, 2000),
            strict=True,
        )
    }
    hashes = {pack_hash(*t, FP) for t in triples}
    assert len(hashes) == len(triples)  # injective
    for t in triples:
        assert unpack_hash(pack_hash(*t, FP), FP) == t


def test_t_fp_02_vectorised_packing_equals_scalar_packing() -> None:
    """T-FP-02: ``pack_hashes`` agrees with ``pack_hash`` element-wise, for any integer dtype."""
    rng = np.random.default_rng(7)
    f1 = rng.integers(0, F_MAX + 1, 5000)
    f2 = rng.integers(0, F_MAX + 1, 5000)
    dt = rng.integers(0, D_MAX + 1, 5000)
    expected = [pack_hash(a, b, c, FP) for a, b, c in zip(f1, f2, dt, strict=True)]
    for dtype in (np.int16, np.uint16, np.int32, np.int64):
        packed = pack_hashes(f1.astype(dtype), f2.astype(dtype), dt.astype(dtype), FP)
        assert packed.dtype == np.uint32
        assert packed.tolist() == expected


def test_t_fp_02_vectorised_packing_equals_scalar_packing_with_quantisation() -> None:
    """T-FP-02 with quantisation steps above 1."""
    rng = np.random.default_rng(8)
    f1 = rng.integers(0, 4 * (F_MAX + 1), 3000)
    f2 = rng.integers(0, 4 * (F_MAX + 1), 3000)
    dt = rng.integers(0, 3 * (D_MAX + 1), 3000)
    expected = [pack_hash(a, b, c, QUANTISED) for a, b, c in zip(f1, f2, dt, strict=True)]
    assert pack_hashes(f1, f2, dt, QUANTISED).tolist() == expected


@pytest.mark.parametrize(
    ("f1", "f2", "dt", "field"),
    [
        (F_MAX + 1, 0, 0, "f1"),
        (-1, 0, 0, "f1"),
        (0, F_MAX + 1, 0, "f2"),
        (0, -1, 0, "f2"),
        (0, 0, D_MAX + 1, "dt"),
        (0, 0, -1, "dt"),
    ],
)
def test_t_fp_03_out_of_range_field_raises_and_never_truncates(
    f1: int, f2: int, dt: int, field: str
) -> None:
    """T-FP-03: a field outside its bits raises ``FingerprintError`` naming the field."""
    with pytest.raises(FingerprintError, match=rf"hash field {field} = "):
        pack_hash(f1, f2, dt, FP)
    arrays = [np.array([0, v, 0]) for v in (f1, f2, dt)]
    with pytest.raises(FingerprintError, match=rf"hash field {field} = {f1 + f2 + dt}"):
        pack_hashes(*arrays, FP)


@pytest.mark.parametrize("h", [-1, 2 ** (2 * FP.freq_bits + FP.dt_bits)])
def test_t_fp_03_unpacking_an_out_of_range_hash_raises(h: int) -> None:
    """T-FP-03: ``unpack_hash`` rejects values outside the configured layout."""
    with pytest.raises(FingerprintError, match=r"outside 0\.\.33554431 \(25 bits\)"):
        unpack_hash(h, FP)


def test_t_fp_05_config_rejects_layouts_that_do_not_fit() -> None:
    """T-FP-05: ``2F + D > 31`` and bit widths too small for ``max_bin``/``dt_max`` are rejected."""
    for changes, field in (
        ({"freq_bits": 12, "dt_bits": 8}, "freq_bits"),  # 2F + D = 32
        ({"freq_bits": 8}, "freq_bits"),  # max_bin 464 does not fit 8 bits
        ({"dt_bits": 6}, "dt_bits"),  # dt_max 127 does not fit 6 bits
    ):
        with pytest.raises(ConfigurationError, match=field):
            dataclasses.replace(FP, **changes)  # type: ignore[arg-type]
    # Quantisation can make a narrower field fit: 464 // 2 = 232 < 2**8.
    assert dataclasses.replace(FP, freq_bits=8, freq_quant_bins=2).freq_bits == 8


def test_t_fp_06_quantisation_floors_each_field() -> None:
    """T-FP-06: ``f = b // freq_quant_bins`` and ``dt = dk // dt_quant_frames``."""
    assert unpack_hash(pack_hash(7, 9, 5, QUANTISED), QUANTISED) == (1, 2, 1)
    assert unpack_hash(pack_hash(8, 11, 6, QUANTISED), QUANTISED) == (2, 2, 2)
    assert unpack_hash(pack_hash(3, 0, 2, QUANTISED), QUANTISED) == (0, 0, 0)


def test_t_fp_17_hashes_fit_31_bits_and_uint32() -> None:
    """T-FP-17: the largest hash of the layout is below ``2**31``; real output is ``uint32``."""
    assert pack_hash(F_MAX, F_MAX, D_MAX, FP) == 2**25 - 1 < 2**MAX_HASH_BITS
    hashes, _ = generate_landmarks(_song_peaks(3), FP)
    assert hashes.dtype == np.uint32
    assert int(hashes.max()) < 2**MAX_HASH_BITS


def test_scalar_packing_rejects_non_integers() -> None:
    """Fields must be integers; a float is a programming error, not a value to round."""
    with pytest.raises(TypeError):
        pack_hash(1.0, 2, 3, FP)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        unpack_hash(1.0, FP)  # type: ignore[arg-type]


def test_vectorised_packing_rejects_bad_arrays() -> None:
    """Non-integer dtypes raise ``TypeError``; mismatched shapes raise ``ValueError``."""
    ok = np.array([1, 2, 3])
    with pytest.raises(TypeError, match="integers"):
        pack_hashes(ok.astype(np.float64), ok, ok, FP)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shape"):
        pack_hashes(ok, ok[:2], ok, FP)


# -------------------------------------------------------------------- landmarks
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_landmarks_equal_the_reference_loop_on_synthetic_songs(seed: int) -> None:
    """``generate_landmarks`` gives exactly the docs/05 section 6.2 loop's output."""
    peaks = _song_peaks(seed)
    hashes, frames = generate_landmarks(peaks, FP)
    assert _as_pairs(hashes, frames) == _reference_landmarks(peaks, FP)


@pytest.mark.parametrize(
    "config",
    [
        dataclasses.replace(FP, target_dt_min_frames=3, target_dt_max_frames=40, fan_out=3),
        dataclasses.replace(FP, fan_out=1),
        dataclasses.replace(FP, fan_out=12),
        QUANTISED,
    ],
    ids=["zone-3..40-fan-3", "fan-1", "fan-12", "quantised"],
)
def test_landmarks_equal_the_reference_loop_for_other_configurations(
    config: FingerprintConfig,
) -> None:
    """The equality holds for other zones, fan-outs, and quantisation steps."""
    peaks = _song_peaks(4, duration_s=10.0)
    hashes, frames = generate_landmarks(peaks, config)
    assert _as_pairs(hashes, frames) == _reference_landmarks(peaks, config)


def test_target_zone_edges_are_inclusive() -> None:
    """Targets exactly ``dt_min`` and ``dt_max`` frames away are paired; one beyond is not."""
    config = dataclasses.replace(FP, target_dt_min_frames=2, target_dt_max_frames=10)
    peaks = _peaks([(0, 100), (1, 101), (2, 102), (10, 110), (11, 111)])
    hashes, frames = generate_landmarks(peaks, config)
    from_frame_0 = [unpack_hash(h, config) for h, k in zip(hashes, frames, strict=True) if k == 0]
    assert sorted(from_frame_0) == [(100, 102, 2), (100, 110, 10)]


def test_targets_are_the_earliest_peaks_of_the_zone_ties_to_lower_bin() -> None:
    """The first ``fan_out`` zone peaks in ``PeakSet`` order are taken, not the strongest."""
    config = dataclasses.replace(FP, fan_out=3)
    cells = [(0, 200), (1, 50), (1, 40), (2, 300), (3, 10), (4, 20)]
    peaks = _peaks(cells)
    loud_late = PeakSet(  # make the late peaks the loudest: strength must not matter
        peaks.frames, peaks.bins, np.array([-30, -30, -30, -30, 0, 0], dtype=np.float32)
    )
    hashes, frames = generate_landmarks(loud_late, config)
    targets = sorted(
        (f1, dt, f2)
        for h, k in zip(hashes, frames, strict=True)
        if k == 0
        for f1, f2, dt in [unpack_hash(int(h), config)]
    )
    assert targets == [(200, 1, 40), (200, 1, 50), (200, 2, 300)]


def test_t_fp_07_every_landmark_lies_in_the_zone_and_anchors_have_at_most_fan_out() -> None:
    """T-FP-07: ``dt`` within ``[dt_min, dt_max]``; at most ``fan_out`` targets per anchor peak."""
    hashes, frames = generate_landmarks(_song_peaks(5), FP)
    fields = [unpack_hash(int(h), FP) for h in hashes]
    assert all(FP.target_dt_min_frames <= dt <= FP.target_dt_max_frames for _, _, dt in fields)
    per_anchor = Counter((int(k), f1) for k, (f1, _, _) in zip(frames, fields, strict=True))
    assert max(per_anchor.values()) <= FP.fan_out


def test_t_fp_08_count_is_bounded_and_the_last_anchors_have_fewer_targets() -> None:
    """T-FP-08: ``len <= fan_out * n_peaks``; anchors near the end run out of targets."""
    peaks = _peaks([(k, 100 + k) for k in range(10)])  # one peak per frame
    hashes, frames = generate_landmarks(peaks, FP)
    assert len(hashes) <= FP.fan_out * len(peaks)
    per_frame = Counter(frames.tolist())
    assert [per_frame.get(k, 0) for k in range(10)] == [5, 5, 5, 5, 5, 4, 3, 2, 1, 0]

    song = _song_peaks(6)
    song_hashes, song_frames = generate_landmarks(song, FP)
    assert len(song_hashes) <= FP.fan_out * len(song)
    assert int(song.frames[-1]) not in set(song_frames.tolist())  # the last frame has no target


def test_t_fp_09_sorted_and_unique_by_anchor_frame_then_hash() -> None:
    """T-FP-09: canonical order, no repeated ``(anchor_frame, hash)`` pair."""
    hashes, frames = generate_landmarks(_song_peaks(7), FP)
    keys = (frames.astype(np.int64) << 32) | hashes.astype(np.int64)
    assert np.all(np.diff(keys) > 0)


def test_t_fp_09_pairs_that_quantise_alike_are_kept_once() -> None:
    """Two anchors in one frame whose bins quantise alike give one landmark, not two."""
    config = dataclasses.replace(FP, freq_quant_bins=2)
    peaks = _peaks([(0, 4), (0, 5), (3, 10)])  # bins 4 and 5 both quantise to 2
    hashes, frames = generate_landmarks(peaks, config)
    assert frames.tolist() == [0]
    assert unpack_hash(int(hashes[0]), config) == (2, 5, 3)


@pytest.mark.parametrize("cells", [[], [(4, 100)]], ids=["no-peaks", "one-peak"])
def test_fewer_than_two_peaks_give_empty_typed_arrays(cells: list[Cell]) -> None:
    """No pair can be formed: empty ``uint32`` and ``int32`` arrays, no error."""
    hashes, frames = generate_landmarks(_peaks(cells), FP)
    assert (len(hashes), len(frames)) == (0, 0)
    assert (hashes.dtype, frames.dtype) == (np.uint32, np.int32)


def test_landmark_arrays_are_read_only() -> None:
    """Outputs are read-only (docs/07 section 1)."""
    hashes, frames = generate_landmarks(_song_peaks(8, duration_s=5.0), FP)
    assert not hashes.flags.writeable
    assert not frames.flags.writeable


def test_landmarks_are_deterministic() -> None:
    """Repeated calls on the same peaks give identical arrays."""
    peaks = _song_peaks(9, duration_s=10.0)
    first, second = generate_landmarks(peaks, FP), generate_landmarks(peaks, FP)
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
