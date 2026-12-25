"""Waveform, spectrogram, peak, and landmark plots (docs/07 section 11; Phases 04-11).

matplotlib is an optional dependency (extras ``viz`` and ``ui``). It is imported inside
the functions, never when this module is imported, so importing the package stays cheap
and works without it (tests T-ARCH-02, T-VIS-02).

Every function draws on the ``Axes`` it is given, or on the ``Axes`` of a new
:class:`matplotlib.figure.Figure` when given none, and returns that ``Axes``. New figures
are created without ``pyplot``, so no global figure state builds up in a long-running
process such as the dashboard, and no GUI backend is needed. Nothing is shown or saved
here; callers do that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.fingerprint.hashing import unpack_hash
from sonic_fingerprint.models import AudioData, Fingerprint, PeakSet, PreparedAudio, Spectrogram

if TYPE_CHECKING:
    from matplotlib.axes import Axes

DEFAULT_DB_RANGE = 80.0
"""Default range shown by :func:`plot_spectrogram`, in dB below the maximum (docs/07 section 11)."""

DEFAULT_MAX_LANDMARKS = 200
"""Default cap on segments drawn by :func:`plot_landmarks`, for legibility (docs/07 section 11)."""

# Presentation only; these change no computed value.
_WAVEFORM_LINE_WIDTH = 0.5
_TIME_LABEL = "Time (s)"
_FREQUENCY_LABEL = "Frequency (Hz)"
_PEAK_MARKER = "x"
_PEAK_MARKER_SIZE = 4.0
_PEAK_COLOUR = "red"  # stands out against the default colour map at every level
_LANDMARK_COLOUR = "white"
_LANDMARK_LINE_WIDTH = 0.6
_LANDMARK_ALPHA = 0.7


def plot_waveform(audio: PreparedAudio | AudioData, ax: Axes | None = None) -> Axes:
    """Plot amplitude against time, one line per channel.

    Args:
        audio: Mono ``PreparedAudio``, or ``AudioData`` with ``(n, channels)`` samples.
        ax: The ``Axes`` to draw on; a new figure is created when ``None``.

    Returns:
        The ``Axes`` drawn on, titled with the source name, with the time axis in seconds
        and the amplitude axis relative to full scale.
    """
    axes = _axes_or_new(ax)
    if isinstance(audio, AudioData):
        samples, name = audio.samples, audio.metadata.source_name
    else:
        samples, name = audio.samples[:, np.newaxis], audio.source_name
    n_samples, n_channels = samples.shape
    times_s = np.arange(n_samples, dtype=np.float64) / audio.sample_rate
    for channel in range(n_channels):
        label = f"channel {channel + 1}" if n_channels > 1 else None
        axes.plot(times_s, samples[:, channel], linewidth=_WAVEFORM_LINE_WIDTH, label=label)
    if n_channels > 1:
        axes.legend(loc="upper right")
    axes.set_xlim(0.0, n_samples / audio.sample_rate)
    axes.set_xlabel(_TIME_LABEL)
    axes.set_ylabel("Amplitude (full scale = 1)")
    axes.set_title(f"{name}: {audio.sample_rate} Hz")
    return axes


def plot_spectrogram(
    spec: Spectrogram, ax: Axes | None = None, *, db_range: float = DEFAULT_DB_RANGE
) -> Axes:
    """Draw the relative-dB spectrogram as an image with a colour bar.

    Each cell is centred on its bin frequency and frame-centre time, so the image extends
    half a bin and half a hop beyond the first and last axis values.

    Args:
        spec: The spectrogram to draw.
        ax: The ``Axes`` to draw on; a new figure is created when ``None``.
        db_range: Levels from ``-db_range`` to 0 dB use the colour scale; lower levels
            show as its lowest colour.

    Returns:
        The ``Axes`` drawn on, with time in seconds, frequency in Hz, and a colour bar in
        dB relative to the spectrogram's maximum.
    """
    axes = _axes_or_new(ax)
    image = axes.imshow(
        spec.db,
        origin="lower",
        aspect="auto",
        extent=_spectrogram_extent(spec),
        vmin=-db_range,
        vmax=0.0,
        interpolation="nearest",
    )
    colour_bar = axes.figure.colorbar(image, ax=axes)
    colour_bar.set_label("Level (dB relative to maximum)")
    axes.set_xlabel(_TIME_LABEL)
    axes.set_ylabel(_FREQUENCY_LABEL)
    return axes


def plot_peaks(spec: Spectrogram, peaks: PeakSet, ax: Axes | None = None) -> Axes:
    """Mark each peak at its frame-centre time and bin frequency.

    Draws markers only, so it can overlay :func:`plot_spectrogram` on the same ``Axes``;
    the limits are set to the spectrogram's extent either way.

    Args:
        spec: The spectrogram the peaks were detected in; supplies the axes.
        peaks: The peaks to mark.
        ax: The ``Axes`` to draw on; a new figure is created when ``None``.

    Returns:
        The ``Axes`` drawn on, with one marker per peak, time in seconds, and frequency
        in Hz.
    """
    axes = _axes_or_new(ax)
    axes.plot(
        spec.times_s[peaks.frames],
        spec.frequencies_hz[peaks.bins],
        linestyle="none",
        marker=_PEAK_MARKER,
        markersize=_PEAK_MARKER_SIZE,
        color=_PEAK_COLOUR,
    )
    left, right, bottom, top = _spectrogram_extent(spec)
    axes.set_xlim(left, right)
    axes.set_ylim(bottom, top)
    axes.set_xlabel(_TIME_LABEL)
    axes.set_ylabel(_FREQUENCY_LABEL)
    return axes


def plot_landmarks(
    spec: Spectrogram,
    peaks: PeakSet,
    fingerprint: Fingerprint,
    config: FingerprintConfig,
    ax: Axes | None = None,
    *,
    max_landmarks: int = DEFAULT_MAX_LANDMARKS,
) -> Axes:
    """Draw the peaks and an anchor-to-target segment for each landmark.

    Each segment is rebuilt from the fingerprint alone: :func:`unpack_hash` gives the
    quantised anchor bin, target bin, and frame difference, and ``anchor_frames`` gives
    the anchor frame, so nothing beyond the fingerprint is stored. With quantisation
    steps above 1 a segment starts at the lower edge of its quantisation cell. When there
    are more than ``max_landmarks`` landmarks an evenly spaced subset is drawn, so the
    plot covers the whole clip.

    Args:
        spec: The spectrogram the fingerprint was built from; supplies the axes.
        peaks: The peaks the fingerprint was built from; drawn by :func:`plot_peaks`.
        fingerprint: The landmarks to draw.
        config: The configuration that produced the fingerprint and the spectrogram.
        ax: The ``Axes`` to draw on; a new figure is created when ``None``.
        max_landmarks: Most segments to draw; at least 0.

    Returns:
        The ``Axes`` drawn on: the peak markers and one segment per drawn landmark.

    Raises:
        ValueError: ``max_landmarks`` is negative, the fingerprint's ``config_id`` differs
            from ``config``'s, or the spectrogram was not computed with ``config``.
    """
    if max_landmarks < 0:
        raise ValueError(f"max_landmarks must be at least 0, got {max_landmarks}")
    if fingerprint.config_id != config.config_id:
        raise ValueError(
            f"fingerprint config_id {fingerprint.config_id} differs from the "
            f"configuration's {config.config_id}"
        )
    if (spec.sample_rate, spec.n_fft, spec.hop_length) != (
        config.sample_rate,
        config.n_fft,
        config.hop_length,
    ):
        raise ValueError("the spectrogram was not computed with this configuration")

    from matplotlib.collections import (
        LineCollection,
    )  # lazy: optional dependency (docs/07 section 11)

    axes = plot_peaks(spec, peaks, ax)
    n = len(fingerprint)
    if n > max_landmarks:
        chosen = np.unique(np.round(np.linspace(0, n - 1, max_landmarks)).astype(np.int64))
    else:
        chosen = np.arange(n)
    segments = []
    for i in chosen.tolist():
        f1_q, f2_q, dt_q = unpack_hash(int(fingerprint.hashes[i]), config)
        anchor_frame = int(fingerprint.anchor_frames[i])
        target_frame = anchor_frame + dt_q * config.dt_quant_frames
        segments.append(
            [
                (_frame_time_s(spec, anchor_frame), _bin_hz(spec, f1_q * config.freq_quant_bins)),
                (_frame_time_s(spec, target_frame), _bin_hz(spec, f2_q * config.freq_quant_bins)),
            ]
        )
    axes.add_collection(
        LineCollection(
            segments,
            colors=_LANDMARK_COLOUR,
            linewidths=_LANDMARK_LINE_WIDTH,
            alpha=_LANDMARK_ALPHA,
        )
    )
    return axes


def _frame_time_s(spec: Spectrogram, frame: int) -> float:
    """Frame-centre time ``(k * H + N / 2) / fs`` in seconds (docs/05 section 3)."""
    return (frame * spec.hop_length + spec.n_fft / 2) / spec.sample_rate


def _bin_hz(spec: Spectrogram, bin_index: int) -> float:
    """Bin frequency ``b * fs / N`` in Hz (docs/05 section 3)."""
    return bin_index * spec.sample_rate / spec.n_fft


def _spectrogram_extent(spec: Spectrogram) -> tuple[float, float, float, float]:
    """Return ``(left, right, bottom, top)``: half a hop and half a bin beyond the axes."""
    half_bin_hz = spec.sample_rate / spec.n_fft / 2.0
    half_hop_s = spec.hop_length / spec.sample_rate / 2.0
    return (
        float(spec.times_s[0]) - half_hop_s,
        float(spec.times_s[-1]) + half_hop_s,
        float(spec.frequencies_hz[0]) - half_bin_hz,
        float(spec.frequencies_hz[-1]) + half_bin_hz,
    )


def _axes_or_new(ax: Axes | None) -> Axes:
    """Return ``ax``, or the single ``Axes`` of a new pyplot-free figure."""
    if ax is not None:
        return ax
    from matplotlib.figure import Figure  # lazy: optional dependency (docs/07 section 11)

    return Figure().add_subplot()
