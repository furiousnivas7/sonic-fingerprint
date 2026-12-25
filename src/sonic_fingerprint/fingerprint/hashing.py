"""Hash packing and landmark generation, pure functions (docs/05 sections 6-7; Phase 06).

A landmark pairs an anchor peak with a later target peak. Its hash packs three quantised
fields into one integer (docs/05 section 7.2)::

    h = (f1 << (F + D)) | (f2 << D) | dt        F = freq_bits, D = dt_bits

``f1`` and ``f2`` are the anchor and target bins divided (floor) by ``freq_quant_bins``,
and ``dt`` is the frame difference divided (floor) by ``dt_quant_frames``. The packing is
injective, so a hash unpacks back into its quantised fields. A field that does not fit
its bits raises :class:`~sonic_fingerprint.errors.FingerprintError`; nothing is ever
truncated.

Determinism (docs/05 section 5.4): targets are taken in ``PeakSet`` order and the output
is sorted by ``(anchor_frame, hash)`` with duplicate pairs removed.
"""

from __future__ import annotations

import operator

import numpy as np
import numpy.typing as npt

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.errors import FingerprintError
from sonic_fingerprint.models import PeakSet

MSG_FIELD_OUT_OF_RANGE = "hash field {field} = {value} is outside 0..{maximum} ({bits} bits)"
MSG_HASH_OUT_OF_RANGE = "hash {value} is outside 0..{maximum} ({bits} bits)"


def pack_hash(f1: int, f2: int, dt: int, config: FingerprintConfig) -> int:
    """Pack one landmark into a hash (docs/05 sections 7.1-7.2).

    Args:
        f1: Anchor bin, before quantisation.
        f2: Target bin, before quantisation.
        dt: Frame difference ``k_target - k_anchor``, before quantisation.
        config: Uses ``freq_quant_bins``, ``dt_quant_frames``, ``freq_bits``, ``dt_bits``.

    Returns:
        The hash, a non-negative ``int`` below ``2 ** (2 * freq_bits + dt_bits)``.

    Raises:
        FingerprintError: A quantised field is negative or does not fit its bits.
        TypeError: An argument is not an integer.
    """
    q1 = _checked_field("f1", operator.index(f1) // config.freq_quant_bins, config.freq_bits)
    q2 = _checked_field("f2", operator.index(f2) // config.freq_quant_bins, config.freq_bits)
    q_dt = _checked_field("dt", operator.index(dt) // config.dt_quant_frames, config.dt_bits)
    return (q1 << (config.freq_bits + config.dt_bits)) | (q2 << config.dt_bits) | q_dt


def unpack_hash(h: int, config: FingerprintConfig) -> tuple[int, int, int]:
    """Split a hash into its quantised fields; the inverse of :func:`pack_hash`.

    Args:
        h: A hash produced with the same configuration.
        config: Uses ``freq_bits`` and ``dt_bits``.

    Returns:
        ``(f1_q, f2_q, dt_q)`` as quantised by :func:`pack_hash`. With the candidate
        quantisation of 1 these are the anchor bin, target bin, and frame difference.

    Raises:
        FingerprintError: ``h`` is negative or wider than the configured layout.
        TypeError: ``h`` is not an integer.
    """
    value = operator.index(h)
    width = 2 * config.freq_bits + config.dt_bits
    if not 0 <= value < 1 << width:
        raise FingerprintError(
            MSG_HASH_OUT_OF_RANGE.format(value=value, maximum=(1 << width) - 1, bits=width)
        )
    f1_q = value >> (config.freq_bits + config.dt_bits)
    f2_q = (value >> config.dt_bits) & ((1 << config.freq_bits) - 1)
    dt_q = value & ((1 << config.dt_bits) - 1)
    return f1_q, f2_q, dt_q


def pack_hashes(
    f1: npt.NDArray[np.integer],
    f2: npt.NDArray[np.integer],
    dt: npt.NDArray[np.integer],
    config: FingerprintConfig,
) -> npt.NDArray[np.uint32]:
    """Vectorised :func:`pack_hash`; agrees with it element by element (test T-FP-02).

    Args:
        f1: Anchor bins, before quantisation; any integer dtype.
        f2: Target bins, same shape.
        dt: Frame differences, same shape.
        config: As for :func:`pack_hash`.

    Returns:
        A new ``uint32`` array of the same shape.

    Raises:
        FingerprintError: A quantised field is negative or does not fit its bits; the
            message names the first offending value.
        ValueError: The arrays differ in shape.
        TypeError: An array does not have an integer dtype.
    """
    arrays = [np.asarray(a) for a in (f1, f2, dt)]
    for array in arrays:
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError(f"hash fields must be integers, got dtype {array.dtype}")
    if not arrays[0].shape == arrays[1].shape == arrays[2].shape:
        raise ValueError(f"hash fields differ in shape: {[a.shape for a in arrays]}")
    a1, a2, a_dt = (a.astype(np.int64) for a in arrays)
    q1 = _checked_fields("f1", a1 // config.freq_quant_bins, config.freq_bits)
    q2 = _checked_fields("f2", a2 // config.freq_quant_bins, config.freq_bits)
    q_dt = _checked_fields("dt", a_dt // config.dt_quant_frames, config.dt_bits)
    packed = (q1 << (config.freq_bits + config.dt_bits)) | (q2 << config.dt_bits) | q_dt
    return packed.astype(np.uint32)


def generate_landmarks(
    peaks: PeakSet, config: FingerprintConfig
) -> tuple[npt.NDArray[np.uint32], npt.NDArray[np.int32]]:
    """Pair each peak with its earliest targets and hash the pairs (docs/05 sections 6-7).

    Every peak is an anchor. Its target zone holds the peaks whose frame lies
    ``target_dt_min_frames`` to ``target_dt_max_frames`` frames (inclusive) after the
    anchor's. The targets are the first ``fan_out`` peaks of the zone in ``PeakSet``
    order: the earliest, ties to the lower bin. The result equals the reference loop of
    docs/05 section 6.2; this version gathers the ``j``-th target of every anchor at once.

    Args:
        peaks: Peaks sorted by ``(frame, bin)``, as ``detect_peaks`` returns them.
        config: Uses ``fan_out``, ``target_dt_min_frames``, ``target_dt_max_frames``, and
            the hash fields of :func:`pack_hash`.

    Returns:
        ``(hashes, anchor_frames)``: read-only ``uint32`` and ``int32`` arrays of equal
        length, at most ``fan_out * len(peaks)``, sorted and unique by
        ``(anchor_frame, hash)``. Fewer than two peaks give empty arrays.

    Raises:
        FingerprintError: A field does not fit the hash layout. A configuration that
            passed validation cannot cause this.
    """
    frames = peaks.frames.astype(np.int64)
    bins = peaks.bins.astype(np.int64)
    zone_start = np.searchsorted(frames, frames + config.target_dt_min_frames, side="left")
    zone_stop = np.searchsorted(frames, frames + config.target_dt_max_frames, side="right")
    anchor_parts = [np.empty(0, dtype=np.int64)]
    target_parts = [np.empty(0, dtype=np.int64)]
    for j in range(config.fan_out):  # the j-th target of every anchor that has one
        target = zone_start + j
        has_target = target < zone_stop
        anchor_parts.append(np.flatnonzero(has_target))
        target_parts.append(target[has_target])
    anchors = np.concatenate(anchor_parts)
    targets = np.concatenate(target_parts)

    hashes = pack_hashes(bins[anchors], bins[targets], frames[targets] - frames[anchors], config)
    anchor_frames = frames[anchors]
    order = np.lexsort((hashes, anchor_frames))  # by anchor frame, then hash
    hashes, anchor_frames = hashes[order], anchor_frames[order]
    is_new = np.ones(len(hashes), dtype=bool)  # drop repeated (anchor_frame, hash) pairs
    is_new[1:] = (np.diff(anchor_frames) != 0) | (np.diff(hashes.astype(np.int64)) != 0)

    out_hashes = hashes[is_new].astype(np.uint32)
    out_frames = anchor_frames[is_new].astype(np.int32)
    out_hashes.flags.writeable = False
    out_frames.flags.writeable = False
    return out_hashes, out_frames


def _checked_field(name: str, value: int, bits: int) -> int:
    """Return ``value`` if it fits ``bits`` unsigned bits; otherwise raise."""
    if not 0 <= value < 1 << bits:
        message = MSG_FIELD_OUT_OF_RANGE.format(
            field=name, value=value, maximum=(1 << bits) - 1, bits=bits
        )
        raise FingerprintError(message)
    return value


def _checked_fields(name: str, values: npt.NDArray[np.int64], bits: int) -> npt.NDArray[np.int64]:
    """Vectorised :func:`_checked_field`; the message names the first bad value."""
    bad = np.flatnonzero((values < 0) | (values >= 1 << bits))
    if len(bad):
        _checked_field(name, int(values[bad[0]]), bits)  # raises with the standard message
    return values
