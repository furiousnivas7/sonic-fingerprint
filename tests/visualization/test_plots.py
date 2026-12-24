"""Tests for ``visualization.plots`` (docs/08 section 9, T-VIS-01..03; docs/07 section 11).

matplotlib is an optional dependency (extras ``viz``/``ui``); tests that draw are skipped,
with a reason, when it is not installed. The lazy-import test needs no matplotlib.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys

import numpy as np
import numpy.typing as npt
import pytest

from sonic_fingerprint.config import FingerprintConfig
from sonic_fingerprint.models import PeakSet, PreparedAudio, Spectrogram
from sonic_fingerprint.signal_processing.peaks import detect_peaks
from sonic_fingerprint.signal_processing.stft import compute_spectrogram
from sonic_fingerprint.visualization import plots

FP = FingerprintConfig()
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
needs_matplotlib = pytest.mark.skipif(
    not HAS_MATPLOTLIB, reason="matplotlib not installed (optional extra 'viz')"
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _prepared(tone) -> PreparedAudio:  # type: ignore[no-untyped-def]
    x = tone(440.0, 2.0) + tone(1500.0, 2.0)
    x = (x / np.max(np.abs(x))).astype(np.float32)
    x.flags.writeable = False
    return PreparedAudio(
        samples=x,
        sample_rate=FP.sample_rate,
        source_sample_rate=FP.sample_rate,
        source_n_channels=1,
        scale_factor=1.0,
        source_name="two-tones",
    )


def _png_bytes(axes) -> bytes:  # type: ignore[no-untyped-def]
    buffer = io.BytesIO()
    axes.figure.savefig(buffer, format="png")
    return buffer.getvalue()


@pytest.fixture
def agg() -> None:
    """Use the non-interactive Agg backend, as in a headless test or server run."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")


# ------------------------------------------------------------------- T-VIS-01
@needs_matplotlib
def test_t_vis_01_plot_waveform_returns_labelled_axes(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """T-VIS-01: ``plot_waveform`` returns an ``Axes`` with time and amplitude labels."""
    from matplotlib.axes import Axes

    prepared = _prepared(tone)
    axes = plots.plot_waveform(prepared)
    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Time (s)"
    assert "Amplitude" in axes.get_ylabel()
    assert axes.get_title() == f"two-tones: {FP.sample_rate} Hz"
    (line,) = axes.get_lines()
    np.testing.assert_array_equal(line.get_ydata(), prepared.samples)
    assert line.get_xdata()[-1] == pytest.approx((len(prepared.samples) - 1) / FP.sample_rate)
    assert _png_bytes(axes).startswith(PNG_SIGNATURE)


@needs_matplotlib
def test_t_vis_01_plot_spectrogram_returns_labelled_axes(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """T-VIS-01: ``plot_spectrogram`` returns an ``Axes`` with labels, an image, a colour bar."""
    from matplotlib.axes import Axes

    spec = compute_spectrogram(_prepared(tone), FP)
    axes = plots.plot_spectrogram(spec)
    assert isinstance(axes, Axes)
    assert axes.get_xlabel() == "Time (s)"
    assert axes.get_ylabel() == "Frequency (Hz)"
    (image,) = axes.get_images()
    assert image.get_clim() == (-plots.DEFAULT_DB_RANGE, 0.0)
    np.testing.assert_array_equal(image.get_array(), spec.db)
    colour_bar_axes = [a for a in axes.figure.axes if a is not axes]
    assert len(colour_bar_axes) == 1
    assert "dB" in colour_bar_axes[0].get_ylabel()
    assert _png_bytes(axes).startswith(PNG_SIGNATURE)


@needs_matplotlib
def test_spectrogram_image_is_centred_on_bins_and_frames(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """Cells are centred on ``frequencies_hz`` and ``times_s``: half a bin/hop of margin."""
    spec = compute_spectrogram(_prepared(tone), FP)
    (image,) = plots.plot_spectrogram(spec).get_images()
    left, right, bottom, top = image.get_extent()
    half_hop_s, half_bin_hz = FP.hop_length / FP.sample_rate / 2, FP.bin_hz / 2
    assert left == pytest.approx(spec.times_s[0] - half_hop_s)
    assert right == pytest.approx(spec.times_s[-1] + half_hop_s)
    assert bottom == pytest.approx(-half_bin_hz)
    assert top == pytest.approx(FP.sample_rate / 2 + half_bin_hz)


@needs_matplotlib
def test_plot_spectrogram_honours_db_range(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """``db_range`` sets the lower end of the colour scale."""
    spec = compute_spectrogram(_prepared(tone), FP)
    (image,) = plots.plot_spectrogram(spec, db_range=50.0).get_images()
    assert image.get_clim() == (-50.0, 0.0)


@needs_matplotlib
def test_plots_draw_on_a_supplied_axes(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """Given an ``Axes``, both functions draw on it and return it."""
    from matplotlib.figure import Figure

    figure = Figure()
    top, bottom = figure.subplots(2, 1)
    prepared = _prepared(tone)
    assert plots.plot_waveform(prepared, ax=top) is top
    assert plots.plot_spectrogram(compute_spectrogram(prepared, FP), ax=bottom) is bottom
    assert len(top.get_lines()) == 1
    assert len(bottom.get_images()) == 1


@needs_matplotlib
def test_plot_waveform_draws_one_line_per_channel(agg, tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """``AudioData`` input: one labelled line per channel, titled with the file name."""
    stereo = np.stack([tone(440.0, 1.0, 44100), tone(880.0, 1.0, 44100)], axis=1)
    audio = audio_data(stereo, 44100, source_name="song.wav")
    axes = plots.plot_waveform(audio)
    lines = axes.get_lines()
    assert [line.get_label() for line in lines] == ["channel 1", "channel 2"]
    np.testing.assert_array_equal(lines[1].get_ydata(), stereo[:, 1])
    assert axes.get_title() == "song.wav: 44100 Hz"
    assert axes.get_legend() is not None


@needs_matplotlib
def test_plots_do_not_modify_their_inputs(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """Plotting leaves the audio and spectrogram arrays untouched."""
    prepared = _prepared(tone)
    spec: Spectrogram = compute_spectrogram(prepared, FP)
    samples_before: npt.NDArray[np.float32] = prepared.samples.copy()
    db_before = spec.db.copy()
    plots.plot_waveform(prepared)
    plots.plot_spectrogram(spec)
    np.testing.assert_array_equal(prepared.samples, samples_before)
    np.testing.assert_array_equal(spec.db, db_before)


@needs_matplotlib
def test_new_figures_bypass_pyplot(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """New figures are plain ``Figure`` objects, not registered with pyplot's global state."""
    import matplotlib.pyplot as plt

    open_before = plt.get_fignums()
    plots.plot_waveform(_prepared(tone))
    assert plt.get_fignums() == open_before


# ------------------------------------------------------------------- T-VIS-03
@needs_matplotlib
def test_t_vis_03_plot_peaks_draws_one_marker_per_peak(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """T-VIS-03: exactly ``len(peaks)`` markers, at frame-centre times and bin frequencies."""
    spec = compute_spectrogram(_prepared(tone), FP)
    peaks = detect_peaks(spec, FP)
    assert len(peaks) > 0
    axes = plots.plot_peaks(spec, peaks)
    (line,) = axes.get_lines()
    assert len(line.get_xdata()) == len(peaks)
    np.testing.assert_array_equal(line.get_xdata(), spec.times_s[peaks.frames])
    np.testing.assert_array_equal(line.get_ydata(), spec.frequencies_hz[peaks.bins])
    assert line.get_linestyle() == "None"  # markers only, no connecting line
    assert line.get_marker() == "x"
    half_hop_s, half_bin_hz = FP.hop_length / FP.sample_rate / 2, FP.bin_hz / 2
    assert axes.get_xlim() == pytest.approx(
        (spec.times_s[0] - half_hop_s, spec.times_s[-1] + half_hop_s)
    )
    assert axes.get_ylim() == pytest.approx((-half_bin_hz, FP.sample_rate / 2 + half_bin_hz))
    assert axes.get_xlabel() == "Time (s)"
    assert axes.get_ylabel() == "Frequency (Hz)"
    assert _png_bytes(axes).startswith(PNG_SIGNATURE)


@needs_matplotlib
def test_plot_peaks_overlays_a_spectrogram_with_the_same_limits(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """Drawn over ``plot_spectrogram`` on one ``Axes``, the markers keep the image's limits."""
    spec = compute_spectrogram(_prepared(tone), FP)
    axes = plots.plot_spectrogram(spec)
    assert plots.plot_peaks(spec, detect_peaks(spec, FP), ax=axes) is axes
    (image,) = axes.get_images()
    left, right, bottom, top = image.get_extent()
    assert axes.get_xlim() == pytest.approx((left, right))
    assert axes.get_ylim() == pytest.approx((bottom, top))
    assert len(axes.get_lines()) == 1


@needs_matplotlib
def test_plot_peaks_with_no_peaks_draws_no_markers(agg, tone) -> None:  # type: ignore[no-untyped-def]
    """An empty ``PeakSet`` is drawn as an empty marker set, without error."""
    spec = compute_spectrogram(_prepared(tone), FP)
    empty = PeakSet(
        frames=np.zeros(0, dtype=np.int32),
        bins=np.zeros(0, dtype=np.int32),
        magnitudes_db=np.zeros(0, dtype=np.float32),
    )
    (line,) = plots.plot_peaks(spec, empty).get_lines()
    assert len(line.get_xdata()) == 0


# ------------------------------------------------------------------- T-VIS-02
def test_t_vis_02_importing_plots_does_not_import_matplotlib() -> None:
    """T-VIS-02: ``import ...visualization.plots`` leaves matplotlib unimported (subprocess)."""
    code = (
        "import sys\n"
        "import sonic_fingerprint.visualization.plots\n"
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib'))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


@needs_matplotlib
def test_t_vis_02_matplotlib_is_imported_when_a_plot_is_drawn() -> None:
    """T-VIS-02 (converse): the import happens on the first plot call."""
    code = (
        "import sys\n"
        "import numpy as np\n"
        "from sonic_fingerprint.models import PreparedAudio\n"
        "from sonic_fingerprint.visualization.plots import plot_waveform\n"
        "x = np.ones(16, dtype=np.float32)\n"
        "audio = PreparedAudio(x, 11025, 11025, 1, 1.0, 'x')\n"
        "before = 'matplotlib' in sys.modules\n"
        "plot_waveform(audio)\n"
        "print(before, 'matplotlib' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "False True"
