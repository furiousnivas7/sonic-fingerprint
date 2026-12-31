"""Offline tests for the pure parts of ``experiments/fetch_jamendo.py`` (OD-07).

The download itself needs a Jamendo client id and the network, so it is exercised in
Phase 10b. Here the licence parsing, the request address and the track selection are
checked against the documented API response shape.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "experiments" / "fetch_jamendo.py"


@pytest.fixture(scope="module")
def fetch() -> ModuleType:
    spec = importlib.util.spec_from_file_location("fetch_jamendo", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["fetch_jamendo"] = module
    spec.loader.exec_module(module)
    return module


def _result(track_id: int, artist: int, **changes: Any) -> dict[str, Any]:
    """A track as the Jamendo API documentation shows it."""
    result: dict[str, Any] = {
        "id": str(track_id),
        "name": f"Track {track_id}",
        "duration": 272,
        "artist_id": str(artist),
        "artist_name": f"Artist {artist}",
        "license_ccurl": "http://creativecommons.org/licenses/by-nc-nd/3.0/",
        "audiodownload": f"https://prod-1.storage.jamendo.com/download/track/{track_id}/mp32/",
        "shareurl": f"https://www.jamendo.com/track/{track_id}",
        "audiodownload_allowed": True,
        "musicinfo": {"tags": {"genres": ["rock"]}},
    }
    result.update(changes)
    return result


@pytest.mark.parametrize(
    ("url", "name"),
    [
        ("http://creativecommons.org/licenses/by-nc-nd/3.0/", "CC BY-NC-ND 3.0"),
        ("https://creativecommons.org/licenses/by-sa/4.0/", "CC BY-SA 4.0"),
        ("http://creativecommons.org/licenses/by/2.5/", "CC BY 2.5"),
        ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0"),
        ("https://example.com/licence", ""),
        ("", ""),
    ],
)
def test_license_name(fetch: ModuleType, url: str, name: str) -> None:
    assert fetch.license_name(url) == name


def test_api_url_asks_for_one_track_per_artist_with_licences(fetch: ModuleType) -> None:
    query = parse_qs(urlparse(fetch.api_url("ID", "jazz", 400)).query)
    assert query["client_id"] == ["ID"]
    assert query["tags"] == ["jazz"]
    assert query["offset"] == ["400"]
    assert query["limit"] == ["200"]
    assert query["groupby"] == ["artist_id"]
    assert query["include"] == ["musicinfo licenses"]
    assert query["durationbetween"] == ["60_600"]


@pytest.mark.parametrize(
    "change",
    [
        {"audiodownload_allowed": False},
        {"audiodownload": ""},
        {"license_ccurl": ""},
        {"duration": 30},
        {"duration": 601},
    ],
)
def test_ineligible_tracks_are_left_out(fetch: ModuleType, change: dict[str, Any]) -> None:
    assert fetch.eligible(_result(1, 1))
    assert not fetch.eligible(_result(1, 1, **change))


def test_select_takes_one_track_per_artist_and_fills_each_genre(fetch: ModuleType) -> None:
    pages = {
        "rock": [_result(1, 10), _result(2, 10), _result(3, 11), _result(4, 12)],
        "jazz": [_result(5, 11), _result(6, 13, audiodownload_allowed=False), _result(7, 14)],
    }
    chosen = fetch.select(pages, quota=2)
    assert [(genre, r["id"]) for genre, r in chosen] == [
        ("jazz", "5"),  # genres in sorted order; artist 11 is taken by jazz first
        ("jazz", "7"),
        ("rock", "1"),  # track 2 repeats artist 10
        ("rock", "4"),  # track 3's artist 11 is already used
    ]
    artists = [r["artist_id"] for _, r in chosen]
    assert len(artists) == len(set(artists))


def test_the_client_id_is_required(
    fetch: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(fetch.CLIENT_ID_VARIABLE, raising=False)
    monkeypatch.setattr(
        sys, "argv", ["fetch", "--data-dir", str(tmp_path), "--manifest", str(tmp_path / "m.csv")]
    )
    assert fetch.main() == 2
    assert fetch.CLIENT_ID_VARIABLE in capsys.readouterr().err
