"""Controlled degradations for evaluation queries (docs/08 section 7; docs/07 section 4.8).

Every function takes a mono signal as a 1-D array, computes in ``float64``, and returns a
**new** ``float32`` array; the input is never modified. All randomness comes from the
``numpy.random.Generator`` the caller passes, so a seed reproduces a result exactly.

``reencode_mp3`` runs the ``ffmpeg`` program (argument list, no shell, time limit) and is
the only function here with I/O; it works in a private temporary folder. Phase 09 added
noise, gain, crop, band-pass and MP3; Phase 10 adds ``reverb`` and ``speed_change``.

These functions build *controlled test conditions*. Results on synthetic songs check the
pipeline; they are not evidence about real recordings (docs/08 section 1).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import soundfile as sf
from scipy.signal import butter, fftconvolve, resample_poly, sosfiltfilt

NoiseKind = Literal["white", "pink"]
NOISE_KINDS: tuple[NoiseKind, ...] = ("white", "pink")

BANDPASS_ORDER = 4
"""``scipy.signal.butter`` order of the band-pass (docs/08 section 7): an 8th-order filter,
applied forwards and backwards (zero phase), so its attenuation in dB is doubled."""

FFMPEG = "ffmpeg"
FFMPEG_TIMEOUT_S = 60.0
"""Upper bound for one ffmpeg run; a clip of a few seconds takes well under a second."""

REVERB_DECAY_DB = 60.0
"""RT60 is the time the impulse response's level takes to fall by this many dB."""

SPEED_MAX_DENOMINATOR = 1000
"""``speed_change`` resamples by the nearest fraction with at most this denominator, so a
factor is applied to within 1e-6 (e.g. 1.01 is exactly 101/100)."""

_DB_POWER = 10.0  # power ratio in dB: 10 * log10
_DB_AMPLITUDE = 20.0  # amplitude ratio in dB: 20 * log10

MSG_NOT_1D = "x must be a 1-D array (mono), got shape {shape}"
MSG_EMPTY = "x must contain at least one sample"
MSG_NOT_FINITE = "x contains NaN or infinite values"
MSG_SILENT = "cannot set an SNR for a silent signal (mean square 0)"
MSG_BAD_KIND = "kind must be one of {kinds}, got {kind!r}"
MSG_BAD_SNR = "snr_db must be a number or +inf, got {snr_db!r}"
MSG_BAD_GAIN = "gain_db must be finite, got {gain_db!r}"
MSG_BAD_CROP = (
    "cannot take {length} samples from sample {start} of a {n}-sample signal "
    "(length_s={length_s}, sr={sr})"
)
MSG_BAD_RATE = "sr must be a positive integer, got {sr!r}"
MSG_BAD_BAND = "need 0 < low_hz < high_hz < sr / 2 = {nyquist} Hz, got {low_hz}, {high_hz}"
MSG_BAD_RT60 = "rt60_s must be finite and give at least one sample at sr={sr}, got {rt60_s!r}"
MSG_BAD_FACTOR = "factor must be finite and > 0, got {factor!r}"
MSG_BAD_BITRATE = "bitrate_kbps must be a positive integer, got {bitrate!r}"
MSG_NO_FFMPEG = "ffmpeg was not found on PATH; it is needed to re-encode as MP3"
MSG_FFMPEG_FAILED = "ffmpeg failed ({step}, exit {code}): {detail}"


def _signal(x: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """Validate a mono signal and return it as a new ``float64`` array."""
    array = np.array(x, dtype=np.float64)  # always a copy
    if array.ndim != 1:
        raise ValueError(MSG_NOT_1D.format(shape=array.shape))
    if array.size == 0:
        raise ValueError(MSG_EMPTY)
    if not np.all(np.isfinite(array)):
        raise ValueError(MSG_NOT_FINITE)
    return array


def _rate(sr: int) -> int:
    if isinstance(sr, bool) or not isinstance(sr, int | np.integer) or sr < 1:
        raise ValueError(MSG_BAD_RATE.format(sr=sr))
    return int(sr)


def _noise(n: int, kind: NoiseKind, rng: np.random.Generator) -> npt.NDArray[np.float64]:
    """Unscaled noise: white Gaussian, or white shaped by ``1/sqrt(f)`` (pink, -3 dB/octave)."""
    white = rng.standard_normal(n)
    if kind == "white":
        return white
    spectrum = np.fft.rfft(white)
    frequencies = np.fft.rfftfreq(n)
    spectrum[0] = 0.0  # no DC component
    spectrum[1:] /= np.sqrt(frequencies[1:])
    return np.fft.irfft(spectrum, n)


def add_noise(
    x: npt.ArrayLike, snr_db: float, kind: NoiseKind, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Add noise at an exact signal-to-noise ratio (docs/08 section 7).

    The noise is scaled so that ``10 * log10(mean(x**2) / mean(noise**2)) == snr_db``, both
    means taken over the whole excerpt. The sum is not clipped.

    Args:
        x: Mono signal, shape ``(n,)``.
        snr_db: Target SNR in dB; ``+inf`` returns a copy of ``x``.
        kind: ``"white"`` (flat spectrum) or ``"pink"`` (power falling 3 dB per octave,
            white noise shaped by ``1/sqrt(f)`` in the frequency domain, DC removed).
        rng: Source of the noise.

    Returns:
        New ``float32`` array of shape ``(n,)``.

    Raises:
        ValueError: ``x`` is not a finite, non-empty 1-D array, is silent, ``kind`` is
            unknown, or ``snr_db`` is NaN or ``-inf``.
    """
    signal = _signal(x)
    if kind not in NOISE_KINDS:
        raise ValueError(MSG_BAD_KIND.format(kinds=NOISE_KINDS, kind=kind))
    if not isinstance(snr_db, int | float) or math.isnan(snr_db) or snr_db == -math.inf:
        raise ValueError(MSG_BAD_SNR.format(snr_db=snr_db))
    if snr_db == math.inf:
        return signal.astype(np.float32)
    signal_power = float(np.mean(signal**2))
    if signal_power == 0.0:
        raise ValueError(MSG_SILENT)
    noise = _noise(signal.size, kind, rng)
    noise_power = float(np.mean(noise**2))
    if noise_power == 0.0:  # a one-sample pink "noise" has only its removed DC term
        raise ValueError(MSG_EMPTY)
    noise *= math.sqrt(signal_power / (noise_power * _DB_POWER ** (snr_db / _DB_POWER)))
    return (signal + noise).astype(np.float32)


def apply_gain(x: npt.ArrayLike, gain_db: float, clip: bool = False) -> npt.NDArray[np.float32]:
    """Multiply by ``10 ** (gain_db / 20)``; optionally hard-clip to ``[-1, 1]``.

    Args:
        x: Mono signal, shape ``(n,)``.
        gain_db: Gain in dB (negative attenuates).
        clip: Clip the result to ``[-1, 1]``, as a full-scale integer recording would.

    Returns:
        New ``float32`` array of shape ``(n,)``.

    Raises:
        ValueError: ``x`` is not a finite, non-empty 1-D array, or ``gain_db`` is not finite.
    """
    signal = _signal(x)
    if not isinstance(gain_db, int | float) or not math.isfinite(gain_db):
        raise ValueError(MSG_BAD_GAIN.format(gain_db=gain_db))
    scaled = signal * _DB_POWER ** (gain_db / _DB_AMPLITUDE)
    if clip:
        scaled = np.clip(scaled, -1.0, 1.0)
    result: npt.NDArray[np.float32] = scaled.astype(np.float32)
    return result


def crop(x: npt.ArrayLike, sr: int, start_sample: int, length_s: float) -> npt.NDArray[np.float32]:
    """Return ``round(length_s * sr)`` samples starting at ``start_sample``.

    Choosing the start (for example with a seeded ``rng.integers``) is the caller's job, so
    one seed reproduces the same excerpts.

    Args:
        x: Mono signal, shape ``(n,)``.
        sr: Sample rate in Hz.
        start_sample: First sample, ``0 <= start_sample``.
        length_s: Length in seconds.

    Returns:
        New ``float32`` array of exactly ``round(length_s * sr)`` samples.

    Raises:
        ValueError: The excerpt is empty or does not lie inside ``x``, or ``sr`` is invalid.
    """
    signal = _signal(x)
    rate = _rate(sr)
    length = round(length_s * rate) if math.isfinite(length_s) else 0
    start = int(start_sample)
    if length < 1 or start < 0 or start + length > signal.size:
        raise ValueError(
            MSG_BAD_CROP.format(
                length=length, start=start, n=signal.size, length_s=length_s, sr=rate
            )
        )
    return signal[start : start + length].astype(np.float32)


def bandpass(x: npt.ArrayLike, sr: int, low_hz: float, high_hz: float) -> npt.NDArray[np.float32]:
    """Zero-phase Butterworth band-pass (docs/08 section 7), e.g. a 300-3 400 Hz phone band.

    Args:
        x: Mono signal, shape ``(n,)``; long enough for ``sosfiltfilt``'s edge padding
            (a few dozen samples).
        sr: Sample rate in Hz.
        low_hz: Lower -3 dB edge (of one pass of the filter) in Hz.
        high_hz: Upper edge in Hz, below the Nyquist frequency.

    Returns:
        New ``float32`` array of shape ``(n,)``.

    Raises:
        ValueError: Invalid signal, rate, or band, or a signal too short to filter.
    """
    signal = _signal(x)
    rate = _rate(sr)
    nyquist = rate / 2
    if not (0 < low_hz < high_hz < nyquist):
        raise ValueError(MSG_BAD_BAND.format(nyquist=nyquist, low_hz=low_hz, high_hz=high_hz))
    sos = butter(BANDPASS_ORDER, [low_hz, high_hz], btype="bandpass", fs=rate, output="sos")
    return np.asarray(sosfiltfilt(sos, signal), dtype=np.float32)


def _ffmpeg(arguments: list[str], step: str) -> bytes:
    """Run ffmpeg with an argument list (no shell); return stdout."""
    program = shutil.which(FFMPEG)
    if program is None:
        raise FileNotFoundError(MSG_NO_FFMPEG)
    result = subprocess.run(  # fixed program, list arguments, no shell
        [program, "-hide_banner", "-loglevel", "error", "-nostdin", *arguments],
        capture_output=True,
        check=False,
        timeout=FFMPEG_TIMEOUT_S,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", "replace").strip().splitlines()
        raise RuntimeError(
            MSG_FFMPEG_FAILED.format(
                step=step, code=result.returncode, detail=detail[-1] if detail else "no output"
            )
        )
    return result.stdout


def reencode_mp3(x: npt.ArrayLike, sr: int, bitrate_kbps: int) -> npt.NDArray[np.float32]:
    """Encode as MP3 with ffmpeg (LAME, constant bitrate) and decode it again with ffmpeg.

    The decoded signal keeps what the codec does to it, including its delay and padding, so
    its length may differ from ``x`` by up to a few thousand samples. Below 32 kHz MPEG
    audio caps the bitrate (64 kbps at 11 025 Hz), so evaluate codecs at 44.1 kHz.

    Args:
        x: Mono signal, shape ``(n,)``, in ``[-1, 1]``.
        sr: Sample rate in Hz; the decoded signal has the same rate.
        bitrate_kbps: Constant bitrate, e.g. 128 or 64.

    Returns:
        New mono ``float32`` array.

    Raises:
        ValueError: Invalid signal, rate, or bitrate.
        FileNotFoundError: ffmpeg is not on ``PATH``.
        RuntimeError: ffmpeg failed.
        subprocess.TimeoutExpired: ffmpeg ran longer than ``FFMPEG_TIMEOUT_S``.
    """
    signal = _signal(x)
    rate = _rate(sr)
    if isinstance(bitrate_kbps, bool) or not isinstance(bitrate_kbps, int) or bitrate_kbps < 1:
        raise ValueError(MSG_BAD_BITRATE.format(bitrate=bitrate_kbps))
    with tempfile.TemporaryDirectory(prefix="sonic-fp-mp3-") as folder:
        source, encoded = Path(folder) / "in.wav", Path(folder) / "out.mp3"
        sf.write(source, signal.astype(np.float32), rate, subtype="FLOAT")
        _ffmpeg(
            ["-i", str(source), "-codec:a", "libmp3lame", "-b:a", f"{bitrate_kbps}k", str(encoded)],
            "encode",
        )
        raw = _ffmpeg(
            ["-i", str(encoded), "-f", "f32le", "-ac", "1", "-ar", str(rate), "pipe:1"],
            "decode",
        )
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def reverb_impulse_response(
    sr: int, rt60_s: float, rng: np.random.Generator
) -> npt.NDArray[np.float64]:
    """Exponentially decaying white noise whose level falls 60 dB in ``rt60_s`` (docs/08 section 7).

    The response lasts ``round(rt60_s * sr)`` samples (it ends 60 dB down) and has unit
    energy, so convolving with it keeps a signal's power roughly unchanged. It is a
    diffuse tail only, with no separate direct path.

    Args:
        sr: Sample rate in Hz.
        rt60_s: Reverberation time in seconds.
        rng: Source of the noise.

    Returns:
        New ``float64`` array of shape ``(round(rt60_s * sr),)``.

    Raises:
        ValueError: ``sr`` is not a positive integer, or ``rt60_s`` is not finite or gives
            no samples.
    """
    rate = _rate(sr)
    if not isinstance(rt60_s, int | float) or not math.isfinite(rt60_s) or round(rt60_s * rate) < 1:
        raise ValueError(MSG_BAD_RT60.format(sr=rate, rt60_s=rt60_s))
    n = round(rt60_s * rate)
    seconds = np.arange(n) / rate
    envelope = _DB_POWER ** (-REVERB_DECAY_DB / _DB_AMPLITUDE * seconds / rt60_s)
    response = rng.standard_normal(n) * envelope
    energy = math.sqrt(float(np.sum(response**2)))
    return response / energy


def reverb(
    x: npt.ArrayLike, sr: int, rt60_s: float, rng: np.random.Generator
) -> npt.NDArray[np.float32]:
    """Convolve with :func:`reverb_impulse_response`, keeping the input's length.

    A synthetic room (docs/08 section 7, EV-05): the reverberant tail beyond the last input
    sample is cut so a query keeps its length.

    Args:
        x: Mono signal, shape ``(n,)``.
        sr: Sample rate in Hz.
        rt60_s: Reverberation time in seconds, e.g. 0.3 or 0.6.
        rng: Source of the impulse response's noise.

    Returns:
        New ``float32`` array of shape ``(n,)``.

    Raises:
        ValueError: Invalid signal, rate, or ``rt60_s``.
    """
    signal = _signal(x)
    response = reverb_impulse_response(sr, rt60_s, rng)
    return np.asarray(fftconvolve(signal, response)[: signal.size], dtype=np.float32)


def speed_change(x: npt.ArrayLike, factor: float) -> npt.NDArray[np.float32]:
    """Play ``factor`` times faster: tempo **and** pitch change together (docs/08 section 7).

    Resamples by the fraction nearest ``factor`` (denominator at most
    ``SPEED_MAX_DENOMINATOR``) and keeps the original sample rate, like a tape or turntable
    running fast. The result has ``ceil(n / factor)`` samples; a tone at ``f`` Hz moves to
    ``factor * f`` Hz.

    Args:
        x: Mono signal, shape ``(n,)``.
        factor: Speed ratio; ``1.02`` is 2 % faster, ``0.95`` 5 % slower.

    Returns:
        New ``float32`` array.

    Raises:
        ValueError: Invalid signal, or ``factor`` not finite and > 0 (or below
            ``1 / (2 * SPEED_MAX_DENOMINATOR)``).
    """
    signal = _signal(x)
    if (
        isinstance(factor, bool)
        or not isinstance(factor, int | float)
        or not math.isfinite(factor)
        or factor <= 0
    ):
        raise ValueError(MSG_BAD_FACTOR.format(factor=factor))
    ratio = Fraction(factor).limit_denominator(SPEED_MAX_DENOMINATOR)
    if ratio == 0:  # a factor below 1 / (2 * SPEED_MAX_DENOMINATOR)
        raise ValueError(MSG_BAD_FACTOR.format(factor=factor))
    if ratio == 1:
        return signal.astype(np.float32)
    resampled = resample_poly(signal, ratio.denominator, ratio.numerator)
    return np.asarray(resampled, dtype=np.float32)
