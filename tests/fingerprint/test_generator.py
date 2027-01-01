"""Tests for ``fingerprint.generator`` (docs/08 section 9.6, T-FP-10, 12-16; docs/07 section 6).

All audio is generated: ``make_song`` for music-like input and pure tones for edge cases.
Results on synthetic audio check correctness; they are not evidence about real music.
"""

from __future__ import annotations

import dataclasses
import logging

import numpy as np
import numpy.typing as npt
import pytest
from candidate_config import CANDIDATE_FINGERPRINT

from sonic_fingerprint.config import AudioConfig
from sonic_fingerprint.errors import SignalTooShortError, SilentAudioError
from sonic_fingerprint.evaluation.synthetic import make_song
from sonic_fingerprint.fingerprint.generator import FingerprintGenerator
from sonic_fingerprint.models import Fingerprint

FP = CANDIDATE_FINGERPRINT  # worked-example values (tests/candidate_config.py)
AC = AudioConfig()
FS, H = FP.sample_rate, FP.hop_length
GENERATOR = FingerprintGenerator(FP, AC)

# T-FP-13: a landmark is "interior" when every peak it depends on lies at least half a
# peak neighbourhood inside the audio, both before and after the shift (docs/08 §9.6).
INTERIOR_MARGIN_FRAMES = FP.peak_neighborhood_frames // 2 + FP.target_dt_max_frames
SHIFT_AGREEMENT_MIN = 0.95  # T-FP-13 (provisional)
SHARE_MEAN_MAX = 0.02  # T-FP-14 bound, set from measurement (docs/08 §9.6)
SHARE_PAIR_MAX = 0.05  # T-FP-14 bound for every pair
GAIN = 0.37  # T-FP-12


def _song(seed: int, duration_s: float) -> npt.NDArray[np.float32]:
    return make_song(seed, duration_s, FS)


def _pairs(fp: Fingerprint) -> set[tuple[int, int]]:
    return set(zip(fp.anchor_frames.tolist(), fp.hashes.tolist(), strict=True))


def _assert_identical(a: Fingerprint, b: Fingerprint) -> None:
    assert np.array_equal(a.hashes, b.hashes)
    assert np.array_equal(a.anchor_frames, b.anchor_frames)
    assert (a.n_peaks, a.duration_s, a.config_id) == (b.n_peaks, b.duration_s, b.config_id)


# ------------------------------------------------------------------------ tests
def test_t_fp_10_repeated_runs_give_identical_fingerprints(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-FP-10: the same audio gives identical arrays, run after run and across instances."""
    audio = audio_data(_song(0, 15.0))
    first = GENERATOR.generate(audio)
    _assert_identical(first, GENERATOR.generate(audio))
    _assert_identical(first, FingerprintGenerator(FP, AC).generate(audio))
    assert len(first) > 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_t_fp_12_gain_scaled_audio_gives_identical_fingerprints(audio_data, seed: int) -> None:  # type: ignore[no-untyped-def]
    """T-FP-12: ``x`` and ``0.37 * x`` give identical fingerprints."""
    x = _song(seed, 15.0)
    _assert_identical(GENERATOR.generate(audio_data(x)), GENERATOR.generate(audio_data(GAIN * x)))


@pytest.mark.parametrize(
    ("m", "mode"), [(1, "prepend"), (7, "prepend"), (43, "prepend"), (7, "crop"), (43, "crop")]
)
def test_t_fp_13_shifting_by_whole_hops_shifts_interior_landmarks(  # type: ignore[no-untyped-def]
    audio_data, m: int, mode: str
) -> None:
    """T-FP-13: shifting by ``m * H`` samples moves >= 95 % of interior landmarks by ``m`` frames.

    ``prepend`` adds ``m * H`` zeros (landmarks move later); ``crop`` removes the first
    ``m * H`` samples (landmarks move earlier).
    """
    x = _song(3, 20.0)
    y = np.concatenate([np.zeros(m * H, np.float32), x]) if mode == "prepend" else x[m * H :]
    shift = m if mode == "prepend" else -m
    original = GENERATOR.analyze(audio_data(x))
    shifted = GENERATOR.analyze(audio_data(y))
    n_original = original.spectrogram.db.shape[1]
    n_shifted = shifted.spectrogram.db.shape[1]
    lo = max(0, -shift) + INTERIOR_MARGIN_FRAMES
    hi = min(n_original, n_shifted - shift) - INTERIOR_MARGIN_FRAMES
    interior = {(k, h) for k, h in _pairs(original.fingerprint) if lo <= k < hi}
    moved = {(k - shift, h) for k, h in _pairs(shifted.fingerprint)}
    assert len(interior) > 300
    assert len(interior & moved) / len(interior) >= SHIFT_AGREEMENT_MIN


def test_t_fp_14_different_songs_share_few_hashes(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-FP-14: 20 synthetic songs x 30 s; mean shared fraction < 2 %, every pair < 5 %.

    Shared fraction of an ordered pair ``(A, B)``: distinct hashes of ``A`` also in ``B``,
    divided by the distinct hashes of ``A``. Measured: mean 1.13 %, max 3.08 % (docs/05
    section 7.4 notes); ``make_song``'s semitone pitch grid is the main cause of sharing.
    """
    distinct = [
        np.unique(GENERATOR.generate(audio_data(_song(100 + s, 30.0))).hashes) for s in range(20)
    ]
    shares = [
        len(np.intersect1d(a, b)) / len(a)
        for i, a in enumerate(distinct)
        for j, b in enumerate(distinct)
        if i != j
    ]
    assert float(np.mean(shares)) < SHARE_MEAN_MAX
    assert max(shares) < SHARE_PAIR_MAX


@pytest.mark.parametrize("freq_hz", [5400.0, 10.0], ids=["above-band", "below-band"])
def test_t_fp_15_too_few_peaks_give_an_empty_fingerprint(tone, audio_data, freq_hz: float) -> None:  # type: ignore[no-untyped-def]
    """T-FP-15: a clip with no in-band peaks gives an empty ``Fingerprint``, no error."""
    fp = GENERATOR.generate(audio_data(tone(freq_hz, 3.0)))
    assert len(fp) == 0
    assert fp.n_peaks == 0
    assert (fp.hashes.dtype, fp.anchor_frames.dtype) == (np.uint32, np.int32)
    assert fp.duration_s == pytest.approx(3.0)
    assert fp.config_id == GENERATOR.config_id


def test_t_fp_16_fingerprint_carries_the_generator_config_id(audio_data) -> None:  # type: ignore[no-untyped-def]
    """T-FP-16: ``Fingerprint.config_id`` equals the generator's, which follows the config."""
    fp = GENERATOR.generate(audio_data(_song(1, 5.0)))
    assert fp.config_id == GENERATOR.config_id == FP.config_id
    other = FingerprintGenerator(dataclasses.replace(FP, fan_out=4), AC)
    assert other.config_id != GENERATOR.config_id
    assert other.generate(audio_data(_song(1, 5.0))).config_id == other.config_id


def test_analyze_returns_consistent_intermediates(audio_data) -> None:  # type: ignore[no-untyped-def]
    """``analyze`` agrees with ``generate``, and its parts describe one another."""
    audio = audio_data(_song(2, 10.0))
    artifacts = GENERATOR.analyze(audio)
    _assert_identical(artifacts.fingerprint, GENERATOR.generate(audio))
    assert artifacts.fingerprint.n_peaks == len(artifacts.peaks)
    assert artifacts.fingerprint.duration_s == artifacts.prepared.duration_s
    assert artifacts.spectrogram.db.shape[1] > int(artifacts.peaks.frames.max())
    assert set(artifacts.fingerprint.anchor_frames.tolist()) <= set(artifacts.peaks.frames.tolist())


def test_stereo_input_at_another_rate_is_fingerprinted(audio_data) -> None:  # type: ignore[no-untyped-def]
    """Stereo 22 050 Hz input goes through preprocessing like any other clip."""
    x = make_song(4, 8.0, 22050)
    fp = GENERATOR.generate(audio_data(np.stack([x, 0.5 * x], axis=1), 22050))
    assert len(fp) > 0
    assert fp.duration_s == pytest.approx(8.0, abs=1e-3)


def test_fingerprint_arrays_are_read_only_and_input_is_unchanged(audio_data) -> None:  # type: ignore[no-untyped-def]
    """Outputs are read-only (docs/07 section 1); the input samples are not modified."""
    audio = audio_data(_song(5, 5.0), writeable=True)
    before = audio.samples.copy()
    fp = GENERATOR.generate(audio)
    assert not fp.hashes.flags.writeable
    assert not fp.anchor_frames.flags.writeable
    assert np.array_equal(audio.samples, before)


def test_silent_audio_raises(audio_data) -> None:  # type: ignore[no-untyped-def]
    """Errors from preprocessing propagate: all-zero input is ``SilentAudioError``."""
    with pytest.raises(SilentAudioError):
        GENERATOR.generate(audio_data(np.zeros(FS, np.float32)))


def test_audio_shorter_than_one_frame_raises(tone, audio_data) -> None:  # type: ignore[no-untyped-def]
    """Errors from the STFT propagate: fewer than ``n_fft`` samples is ``SignalTooShortError``."""
    with pytest.raises(SignalTooShortError):
        GENERATOR.generate(audio_data(tone(440.0, (FP.n_fft - 1) / FS)))


def test_generate_logs_a_debug_summary(audio_data, caplog) -> None:  # type: ignore[no-untyped-def]
    """One DEBUG record names the source and the counts."""
    with caplog.at_level(logging.DEBUG, logger="sonic_fingerprint.fingerprint.generator"):
        fp = GENERATOR.generate(audio_data(_song(6, 5.0), source_name="clip.wav"))
    messages = [r.getMessage() for r in caplog.records if r.name.endswith("generator")]
    assert messages == [
        f"fingerprint of clip.wav: {len(fp)} landmarks from {fp.n_peaks} peaks over 5.00 s"
    ]
