"""Fixtures for the database tests (docs/08 section 9.7).

Fingerprints are random but valid: sorted and unique by ``(anchor_frame, hash)``, every
hash below ``2**31``, and tagged with the default configuration's ``config_id``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from sonic_fingerprint.config import FingerprintConfig, LibraryConfig
from sonic_fingerprint.database.repository import FingerprintRepository
from sonic_fingerprint.models import Fingerprint

FP_CONFIG = FingerprintConfig()
HASH_SPACE = 1 << 25  # the default layout's hashes (docs/05 section 7.2)
MAX_FRAME = 20_000  # about 7.7 minutes of frames at the default hop
SONG_DURATION_S = 60.0  # metadata only; nothing checks it against the frames

FingerprintFactory = Callable[..., Fingerprint]
ShaFactory = Callable[[object], str]


def random_fingerprint(
    n: int,
    seed: int,
    *,
    config_id: str = FP_CONFIG.config_id,
    hash_space: int = HASH_SPACE,
    max_frame: int = MAX_FRAME,
) -> Fingerprint:
    """Return a valid fingerprint of at most ``n`` random landmarks (duplicates removed)."""
    rng = np.random.default_rng(seed)
    frames = rng.integers(0, max_frame, n, dtype=np.int64)
    hashes = rng.integers(0, hash_space, n, dtype=np.int64)
    pairs = np.unique(np.stack([frames, hashes], axis=1), axis=0)  # sorted by (frame, hash)
    return Fingerprint(
        hashes=pairs[:, 1].astype(np.uint32),
        anchor_frames=pairs[:, 0].astype(np.int32),
        n_peaks=max(1, n // 5),
        duration_s=SONG_DURATION_S,
        config_id=config_id,
    )


def fake_sha256(label: object) -> str:
    """Return a 64-character hex digest standing in for an audio file's SHA-256."""
    return hashlib.sha256(str(label).encode("utf-8")).hexdigest()


@pytest.fixture
def make_fingerprint() -> FingerprintFactory:
    """Provide :func:`random_fingerprint`."""
    return random_fingerprint


@pytest.fixture
def sha() -> ShaFactory:
    """Provide :func:`fake_sha256`."""
    return fake_sha256


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """Path of a library file that does not exist yet."""
    return tmp_path / "library.sqlite3"


@pytest.fixture
def repo(db_path: Path) -> Iterator[FingerprintRepository]:
    """A new, empty file-backed library with the default configuration."""
    repository = FingerprintRepository.open(db_path, FP_CONFIG, LibraryConfig())
    yield repository
    repository.close()
