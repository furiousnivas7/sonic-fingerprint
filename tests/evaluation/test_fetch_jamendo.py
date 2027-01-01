"""Offline tests for the pure parts of ``experiments/fetch_jamendo.py`` (OD-07).

The download itself needs a Jamendo client id and the network, so it is exercised in
Phase 10b. Here the licence parsing, the request address, the track selection and the
manifest curation are checked against the documented API response shape.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest

from sonic_fingerprint.evaluation.dataset import Track, load_manifest, split_tracks, write_manifest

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


def test_a_rejected_client_id_gives_one_line_and_no_download(
    fetch: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answer = {
        "headers": {
            "status": "failed",
            "error_message": "Jamendo Api Invalid Client Id Error: not authorized.",
        },
        "results": [],
    }
    monkeypatch.setenv(fetch.CLIENT_ID_VARIABLE, "not-a-real-id")
    monkeypatch.setattr(fetch, "_get", lambda url: json.dumps(answer).encode())
    monkeypatch.setattr(
        sys, "argv", ["fetch", "--data-dir", str(tmp_path), "--manifest", str(tmp_path / "m.csv")]
    )
    assert fetch.main() == 3
    err = capsys.readouterr().err
    assert "Invalid Client Id" in err
    assert "Traceback" not in err
    assert "not-a-real-id" not in err
    assert not (tmp_path / "audio").exists()
    assert not (tmp_path / "m.csv").exists()


class _Response:
    def __init__(self, data: bytes) -> None:
        self.data = data

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.data


def test_get_retries_network_failures_with_a_doubling_wait(
    fetch: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []
    waits: list[float] = []

    def flaky(request: Any, timeout: float) -> _Response:
        calls.append(request.full_url)
        if len(calls) < fetch.ATTEMPTS:
            raise TimeoutError("The read operation timed out")
        return _Response(b"audio")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(fetch.time, "sleep", waits.append)
    assert fetch._get("https://example.invalid/t.mp3") == b"audio"
    assert len(calls) == fetch.ATTEMPTS
    assert waits == [fetch.RETRY_WAIT_S * 2**i for i in range(fetch.ATTEMPTS - 1)]


def test_get_gives_up_after_the_last_attempt(
    fetch: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(request: Any, timeout: float) -> _Response:
        raise ConnectionResetError("reset")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", down)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(ConnectionResetError):
        fetch._get("https://example.invalid/t.mp3")


def test_a_failed_download_leaves_no_file(
    fetch: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def down(url: str) -> bytes:
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(fetch, "_get", down)
    path = tmp_path / "jamendo_1.mp3"
    problem = fetch._download("https://example.invalid/t.mp3", path)
    assert problem is not None and "TimeoutError" in problem
    assert list(tmp_path.iterdir()) == []


def test_a_download_is_renamed_only_when_complete(
    fetch: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(fetch, "_get", lambda url: b"audio")
    path = tmp_path / "jamendo_1.mp3"
    assert fetch._download("https://example.invalid/t.mp3", path) is None
    assert [p.name for p in tmp_path.iterdir()] == [path.name]
    assert path.read_bytes() == b"audio"


def test_an_unreachable_api_gives_one_line(
    fetch: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def down(url: str) -> bytes:
        raise TimeoutError("timed out")

    monkeypatch.setenv(fetch.CLIENT_ID_VARIABLE, "some-id")
    monkeypatch.setattr(fetch, "_get", down)
    monkeypatch.setattr(
        sys, "argv", ["fetch", "--data-dir", str(tmp_path), "--manifest", str(tmp_path / "m.csv")]
    )
    assert fetch.main() == 4
    err = capsys.readouterr().err
    assert "could not reach Jamendo" in err and "Traceback" not in err


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Josh Woodward", "Josh Woodward (Instrumental Versions)"),
        ("Bralitz", "bralitz"),
        ("Axl & Arth", "Axl &amp; Arth"),
        ("Sigur  Rós", "SIGUR RÓS [live]"),
    ],
)
def test_artist_key_treats_one_musician_as_one_artist(
    fetch: ModuleType, first: str, second: str
) -> None:
    assert fetch.artist_key(first) == fetch.artist_key(second) != ""


def test_artist_key_keeps_other_scripts_and_bracket_only_names(fetch: ModuleType) -> None:
    names = ["Соловьев Андрей", "Андрей Коваленко", "(:amness:)", "(:other:)"]
    keys = [fetch.artist_key(name) for name in names]
    assert all(keys) and len(set(keys)) == len(keys)
    assert fetch.artist_key("") == ""


def test_select_skips_a_second_account_with_the_same_name(fetch: ModuleType) -> None:
    pages = {
        "jazz": [_result(1, 10, artist_name="Bralitz"), _result(2, 11)],
        "rock": [_result(3, 12, artist_name="Bralitz"), _result(4, 13)],
        "pop": [_result(5, 14, artist_name=""), _result(6, 15, artist_name="")],
    }
    chosen = fetch.select(pages, quota=1)
    assert [r["id"] for _, r in chosen] == ["1", "5", "4"]  # an empty name repeats nothing
    assert [r["id"] for _, r in fetch.select(pages, quota=2)] == ["1", "2", "5", "6", "4"]


def _track(number: int, artist: str, genre: str = "rock", **changes: Any) -> Track:
    fields: dict[str, Any] = {
        "track_id": f"jamendo_{number}",
        "source": "jamendo",
        "source_url": f"https://www.jamendo.com/track/{number}",
        "title": f"Track {number}",
        "artist": artist,
        "license": "CC BY 3.0",
        "license_url": "http://creativecommons.org/licenses/by/3.0/",
        "duration_s": 200.0,
        "sha256": f"{number:064x}",
        "pool": "test",
        "role": "unknown",
        "file": f"audio/jamendo_{number}.mp3",
        "genre": genre,
    }
    fields.update(changes)
    return Track(**fields)


def test_curate_keeps_the_first_track_of_each_artist_and_recording(fetch: ModuleType) -> None:
    tracks = [
        _track(1, "Josh Woodward"),
        _track(2, "Josh Woodward (Instrumental Versions)"),
        _track(3, "Other", sha256=f"{1:064x}"),  # same audio as track 1
        _track(4, "Tom &amp; Jerry", title="Rock &amp; Roll"),
        _track(5, "Tom & Jerry"),
        _track(6, ""),
        _track(7, ""),
    ]
    kept, left_out = fetch.curate(tracks)
    assert [track.track_id for track in kept] == [
        "jamendo_1",
        "jamendo_4",
        "jamendo_6",
        "jamendo_7",
    ]
    assert left_out == [
        "jamendo_2: same artist as jamendo_1 (Josh Woodward (Instrumental Versions))",
        "jamendo_3: same audio as jamendo_1",
        "jamendo_5: same artist as jamendo_4 (Tom & Jerry)",
    ]
    assert (kept[1].artist, kept[1].title) == ("Tom & Jerry", "Rock & Roll")
    split = split_tracks([(track.track_id, track.genre) for track in kept])
    assert {track.track_id: (track.pool, track.role) for track in kept} == split


def test_rebuild_curates_the_manifest_without_the_network(
    fetch: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = tmp_path / "m.csv"
    write_manifest(
        manifest,
        [
            _track(1, "Bralitz", genre="songwriter"),
            _track(2, "Bralitz", genre="jazz"),  # the earlier genre is kept, as select does
            _track(3, "A &amp; B", genre="jazz"),
        ],
    )

    def offline(url: str) -> bytes:
        raise AssertionError("the network was used")

    monkeypatch.delenv(fetch.CLIENT_ID_VARIABLE, raising=False)
    monkeypatch.setattr(fetch, "_get", offline)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fetch", "--data-dir", str(tmp_path), "--manifest", str(manifest), "--rebuild"],
    )
    assert fetch.main() == 0
    out = capsys.readouterr().out
    assert "left out jamendo_1: same artist as jamendo_2 (Bralitz)" in out
    assert "wrote 2 tracks" in out
    tracks = load_manifest(manifest)
    assert [(t.track_id, t.artist) for t in tracks] == [
        ("jamendo_2", "Bralitz"),
        ("jamendo_3", "A & B"),
    ]
    assert {t.track_id: (t.pool, t.role) for t in tracks} == split_tracks(
        [(t.track_id, t.genre) for t in tracks]
    )
    fetch.main()  # a second rebuild changes nothing
    assert load_manifest(manifest) == tracks
