"""Phase 02 demo: show the message for every way ``load_audio`` can reject an input.

Run with ``python experiments/demo_loader_errors.py``. Every input is generated inside a
temporary directory that is deleted afterwards; no audio is read from or written to the
repository. The last rows show inputs that are accepted, for contrast.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf

from sonic_fingerprint import AudioConfig, AudioError, load_audio

RATE = 44100
TONE_HZ = 1000.0


def _tone(seconds: float) -> npt.NDArray[np.float32]:
    t = np.arange(round(seconds * RATE)) / RATE
    return (0.5 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.float32)


def _cases(d: Path) -> list[tuple[str, Callable[[], Path], AudioConfig]]:
    """Return (label, make-input, config) for each demonstrated case."""
    default = AudioConfig()

    def write(
        name: str, data: npt.NDArray[np.float32], fmt: str = "WAV", subtype: str = "PCM_16"
    ) -> Path:
        path = d / name
        sf.write(path, data, RATE, format=fmt, subtype=subtype)
        return path

    def raw(name: str, payload: bytes) -> Path:
        path = d / name
        path.write_bytes(payload)
        return path

    def folder() -> Path:
        path = d / "album.wav"
        path.mkdir()
        return path

    def unreadable() -> Path:
        path = write("locked.wav", _tone(3.0))
        path.chmod(0)
        return path

    def with_nan() -> Path:
        data = _tone(3.0)
        data[500] = np.nan
        return write("nan.wav", data, subtype="FLOAT")

    cases: list[tuple[str, Callable[[], Path], AudioConfig]] = [
        ("missing file", lambda: d / "missing.wav", default),
        ("directory", folder, default),
        ("0-byte file", lambda: raw("empty.wav", b""), default),
        ("zero-frame WAV", lambda: write("zero.wav", np.zeros((0, 1), np.float32)), default),
        ("random bytes", lambda: raw("noise.wav", np.random.default_rng(0).bytes(20)), default),
        ("text file", lambda: raw("notes.txt", b"not audio\n" * 20), default),
        ("AIFF (decodable, unsupported)", lambda: write("a.aiff", _tone(3.0), "AIFF"), default),
        ("0.5 s clip", lambda: write("short.wav", _tone(0.5)), default),
        ("3 s clip, 2 s limit", lambda: write("long.wav", _tone(3.0)), AudioConfig(1.0, 2.0)),
        ("NaN in a float WAV", with_nan, default),
        ("accepted: WAV", lambda: write("ok.wav", _tone(3.0)), default),
        ("accepted: WAVEX (as WAV)", lambda: write("ok_ex.wav", _tone(3.0), "WAVEX"), default),
        ("accepted: WAV named .txt", lambda: write("notaudio.txt", _tone(3.0)), default),
    ]
    if sys.platform != "win32" and os.geteuid() != 0:
        cases.insert(2, ("unreadable file", unreadable, default))
    return cases


def main() -> None:
    """Build each input, try to load it, and print the outcome."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for label, make, config in _cases(d):
            path = make()
            try:
                audio = load_audio(path, config)
            except AudioError as exc:
                print(f"{label:30s} {type(exc).__name__:24s} {exc}")
            else:
                meta = audio.metadata
                summary = (
                    f"{meta.source_name}: {meta.format}/{meta.subtype}, {meta.sample_rate} Hz,"
                    f" {meta.n_channels} ch, {meta.duration_s:.2f} s"
                )
                print(f"{label:30s} {'(loaded)':24s} {summary}")
            finally:
                if path.exists() and not path.is_dir():
                    path.chmod(0o600)  # let TemporaryDirectory clean up the locked file


if __name__ == "__main__":
    main()
