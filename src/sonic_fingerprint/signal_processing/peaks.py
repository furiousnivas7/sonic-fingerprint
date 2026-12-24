"""Local-maximum peak detection: the sparse constellation (docs/05 section 5; Phase 05).

Pure functions with no I/O. A cell of the spectrogram is a peak when it is the loudest
cell in a ``peak_neighborhood_bins x peak_neighborhood_frames`` rectangle around it and
louder than ``peak_floor_db``. Density is then capped per one-second block.

Determinism (docs/05 section 5.4): the result is sorted by ``(frame, bin)``; the cap ranks
by ``(-S, frame, bin)``; nothing depends on set or hash-table iteration order. Exactly
tied cells are all peaks (docs/05 section 5.2).
"""

from __future__ import annotations

import itertools
import logging

import numpy as np
import numpy.typing as npt
from scipy.ndimage import maximum_filter

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.models import PeakSet, Spectrogram

log = logging.getLogger(__name__)


def detect_peaks(spec: Spectrogram, config: FingerprintConfig) -> PeakSet:
    """Find the spectral peaks of a spectrogram (docs/05 sections 5.1-5.3).

    Steps: crop to bins ``min_bin..max_bin`` first, so energy outside the band cannot
    suppress peaks inside it; take the neighbourhood maximum, counting cells outside the
    array as ``-inf`` so peaks at the edges are not penalised; keep cells equal to it and
    strictly above ``peak_floor_db``; sort by ``(frame, bin)``; keep at most
    ``max_peaks_per_second`` per one-second block, ``block(k) = (k * hop) // fs``.

    Args:
        spec: Spectrogram in dB relative to its maximum. Not modified.
        config: Uses ``peak_neighborhood_bins``, ``peak_neighborhood_frames`` (odd),
            ``peak_floor_db``, ``min_bin``/``max_bin`` (from ``peak_min_hz``/``peak_max_hz``),
            ``max_peaks_per_second``, ``hop_length``, and ``sample_rate``. It must be the
            configuration the spectrogram was computed with.

    Returns:
        The peaks, sorted by ``(frame, bin)`` with unique pairs; ``int32`` frames and bins
        of the full spectrogram, ``float32`` magnitudes in dB with
        ``peak_floor_db < magnitude <= 0``; all three arrays read-only.
    """
    band = spec.db[config.min_bin : config.max_bin + 1]
    neighbourhood_max = maximum_filter(
        band,
        size=(config.peak_neighborhood_bins, config.peak_neighborhood_frames),
        mode="constant",
        cval=-np.inf,
    )
    is_peak = (band == neighbourhood_max) & (band > config.peak_floor_db)
    band_bins, frames = np.nonzero(is_peak)
    bins = band_bins + config.min_bin
    magnitudes: npt.NDArray[np.float32] = spec.db[bins, frames]

    order = np.lexsort((bins, frames))  # by frame, then bin
    frames, bins, magnitudes = frames[order], bins[order], magnitudes[order]
    keep, n_capped = _cap_per_second(frames, bins, magnitudes, config)

    peaks = PeakSet(
        frames=frames[keep].astype(np.int32),
        bins=bins[keep].astype(np.int32),
        magnitudes_db=magnitudes[keep].astype(np.float32),
    )
    for array in (peaks.frames, peaks.bins, peaks.magnitudes_db):
        array.flags.writeable = False
    duration_s = spec.db.shape[1] * config.hop_length / config.sample_rate
    log.debug(
        "peaks: %d (%.1f/s); cap of %d/s bound in %d block(s)",
        len(peaks),
        len(peaks) / duration_s,
        config.max_peaks_per_second,
        n_capped,
    )
    return peaks


def _cap_per_second(
    frames: npt.NDArray[np.intp],
    bins: npt.NDArray[np.intp],
    magnitudes: npt.NDArray[np.float32],
    config: FingerprintConfig,
) -> tuple[npt.NDArray[np.bool_], int]:
    """Choose which peaks survive the per-second cap (docs/05 section 5.3, control 3).

    Args:
        frames: Peak frames, sorted ascending (so each block is a contiguous run).
        bins: Peak bins, in the same order.
        magnitudes: Peak levels in dB, in the same order.
        config: Uses ``max_peaks_per_second``, ``hop_length``, and ``sample_rate``.

    Returns:
        A keep-mask aligned with the inputs, and the number of blocks where the cap
        removed peaks. Within a block the loudest peaks are kept; ties go to the smaller
        ``(frame, bin)``.
    """
    cap = config.max_peaks_per_second
    block = (frames.astype(np.int64) * config.hop_length) // config.sample_rate
    # First peak of each block, then one past the last peak; empty input gives no blocks.
    bounds = np.append(np.flatnonzero(np.diff(block, prepend=-1)), len(block)).tolist()
    keep = np.zeros(len(block), dtype=bool)
    n_capped = 0
    for lo, hi in itertools.pairwise(bounds):
        if hi - lo <= cap:
            keep[lo:hi] = True
            continue
        rank = np.lexsort((bins[lo:hi], frames[lo:hi], -magnitudes[lo:hi]))  # (-S, k, b)
        keep[lo + rank[:cap]] = True
        n_capped += 1
    return keep, n_capped
