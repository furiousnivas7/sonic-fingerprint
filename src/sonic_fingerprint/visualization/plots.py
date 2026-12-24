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

from sonic_fingerprint.models import AudioData, PeakSet, PreparedAudio, Spectrogram

if TYPE_CHECKING:
    from matplotlib.axes import Axes

DEFAULT_DB_RANGE = 80.0
"""Default range shown by :func:`plot_spectrogram`, in dB below the maximum (docs/07 section 11)."""

# Presentation only; these change no computed value.
_WAVEFORM_LINE_WIDTH = 0.5
_TIME_LABEL = "Time (s)"
_FREQUENCY_LABEL = "Frequency (Hz)"
_PEAK_MARKER = "x"
_PEAK_MARKER_SIZE = 4.0
_PEAK_COLOUR = "red"  # stands out against the default colour map at every level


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
