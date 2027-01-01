"""Checks of the real evaluation dataset (docs/08 sections 6.2 and 6.4; NFR-09).

These run only when the committed manifest exists and ``SONIC_FP_DATA_DIR`` names the
folder holding its audio; otherwise they are skipped, because the audio is never
committed.
"""

from __future__ import annotations

import html
import importlib.util
import os
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from sonic_fingerprint.evaluation.dataset import (
    UNKNOWN_EVERY,
    Track,
    load_manifest,
    split_tracks,
    verify_files,
)

pytestmark = pytest.mark.realdata

MANIFEST = Path(__file__).resolve().parents[2] / "data" / "manifests" / "tracks.csv"
DATA_DIR_ENV = "SONIC_FP_DATA_DIR"
LICENCE_PREFIXES = ("CC ", "CC0 ", "Public Domain Mark ")
FETCH_SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "fetch_jamendo.py"


@pytest.fixture(scope="module")
def fetch() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_jamendo", FETCH_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_jamendo"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tracks() -> tuple[Track, ...]:
    if not MANIFEST.is_file():
        pytest.skip(f"no manifest at {MANIFEST}")
    return load_manifest(MANIFEST)


@pytest.fixture(scope="module")
def data_dir() -> Path:
    value = os.environ.get(DATA_DIR_ENV, "")
    if not value or not Path(value).is_dir():
        pytest.skip(f"set {DATA_DIR_ENV} to the dataset folder to check the audio")
    return Path(value)


def test_every_file_matches_its_checksum(tracks: tuple[Track, ...], data_dir: Path) -> None:
    verify_files(tracks, data_dir)


def test_every_track_has_a_creative_commons_or_public_domain_licence(
    tracks: tuple[Track, ...],
) -> None:
    for track in tracks:
        assert track.license.startswith(LICENCE_PREFIXES), track.track_id
        assert track.license_url.startswith(("http://", "https://")), track.track_id
        assert track.source_url.startswith(("http://", "https://")), track.track_id


def test_pools_and_roles_are_the_recorded_split(tracks: tuple[Track, ...]) -> None:
    assigned = split_tracks([(track.track_id, track.genre) for track in tracks])
    for track in tracks:
        assert (track.pool, track.role) == assigned[track.track_id], track.track_id


def test_pools_are_balanced(tracks: tuple[Track, ...]) -> None:
    pools = Counter(track.pool for track in tracks)
    assert abs(pools["dev"] - pools["test"]) <= len({track.genre for track in tracks})
    for pool in ("dev", "test"):
        members = [track for track in tracks if track.pool == pool]
        unknown = sum(track.role == "unknown" for track in members)
        assert unknown == pytest.approx(len(members) / UNKNOWN_EVERY, abs=len(members) * 0.05)


def test_one_track_per_artist(tracks: tuple[Track, ...], fetch: ModuleType) -> None:
    """Names are compared as the download script compares them, so one musician's second
    account ("... (Instrumental Versions)") counts as the same artist."""
    artists = Counter(fetch.artist_key(track.artist) for track in tracks if track.artist)
    repeated = {name: count for name, count in artists.items() if count > 1}
    assert not repeated


def test_text_has_no_html_escapes(tracks: tuple[Track, ...]) -> None:
    escaped = [
        t.track_id for t in tracks if html.unescape(t.title + t.artist) != t.title + t.artist
    ]
    assert not escaped
