"""Build the Phase 10 evaluation dataset from Jamendo (OD-07; docs/08 section 6).

Downloads Creative-Commons tracks whose artists allow downloads, one track per artist,
spread evenly over Jamendo's genre tags, into ``<data-dir>/audio/``; records each
track's licence, measured duration and SHA-256; assigns pools and roles with the seeded
split (``evaluation.dataset.split_tracks``); and writes the manifest.

The Jamendo client id is read from the ``JAMENDO_CLIENT_ID`` environment variable. It is
never printed, logged, or written to the manifest. Register one at
https://devportal.jamendo.com (free for non-commercial use).

Usage::

    export JAMENDO_CLIENT_ID=...
    python experiments/fetch_jamendo.py --data-dir ~/dev/sonic-fingerprint-data
        --manifest data/manifests/tracks.csv --count 400   # one command line

The audio stays outside the repository (docs/08 section 6.7); only the manifest is
committed. The package itself never uses the network (NFR-05): this script does.
Re-running it skips files already downloaded.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import soundfile as sf

from sonic_fingerprint.evaluation.dataset import (
    Track,
    file_sha256,
    split_tracks,
    write_manifest,
)

API = "https://api.jamendo.com/v3.0/tracks/"
GENRES = (
    "classical", "electronic", "jazz", "pop", "hiphop", "relaxation",
    "rock", "songwriter", "world", "metal", "soundtrack",
)  # fmt: skip
"""Genre tags listed in Jamendo's track API documentation."""
PAGE_SIZE = 200  # the API's maximum
MIN_DURATION_S = 60
MAX_DURATION_S = 600  # AudioConfig.max_duration_s: longer files would be rejected
PAUSE_S = 0.5  # between downloads, to be polite to the server
TIMEOUT_S = 60.0
USER_AGENT = "sonic-fingerprint-evaluation/0.1"  # generic: no personal details
CLIENT_ID_VARIABLE = "JAMENDO_CLIENT_ID"
SOURCE = "jamendo"

_LICENCE = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/([0-9.]+)")


def license_name(url: str) -> str:
    """``"http://creativecommons.org/licenses/by-nc-sa/3.0/"`` to ``"CC BY-NC-SA 3.0"``.

    Returns ``""`` for anything that is not a Creative Commons licence address, so the
    track is left out (the manifest requires a licence).
    """
    match = _LICENCE.search(url or "")
    if match is None:
        return ""
    kind, code, version = match.groups()
    if kind == "publicdomain":
        return f"CC0 {version}" if code == "zero" else f"Public Domain Mark {version}"
    return f"CC {code.upper()} {version}"


def api_url(client_id: str, genre: str, offset: int) -> str:
    """Address of one page of tracks for one genre tag."""
    query = {
        "client_id": client_id,
        "format": "json",
        "limit": str(PAGE_SIZE),
        "offset": str(offset),
        "tags": genre,
        "groupby": "artist_id",
        "include": "musicinfo licenses",
        "order": "popularity_total",
        "durationbetween": f"{MIN_DURATION_S}_{MAX_DURATION_S}",
        "audiodlformat": "mp32",
    }
    return f"{API}?{urllib.parse.urlencode(query)}"


def eligible(result: Mapping[str, Any]) -> bool:
    """Downloadable, licensed, with a download address and a duration in range."""
    duration = result.get("duration") or 0
    return bool(
        result.get("audiodownload_allowed")
        and result.get("audiodownload")
        and license_name(str(result.get("license_ccurl", "")))
        and MIN_DURATION_S <= int(duration) <= MAX_DURATION_S
    )


def select(
    pages: Mapping[str, Iterable[Mapping[str, Any]]], quota: int
) -> list[tuple[str, Mapping[str, Any]]]:
    """Pick up to ``quota`` eligible tracks per genre, one per artist across all genres.

    Args:
        pages: Genre to its API results, in the API's order.
        quota: Tracks wanted per genre.

    Returns:
        ``(genre, result)`` pairs, genres in sorted order.
    """
    artists: set[str] = set()
    ids: set[str] = set()
    chosen: list[tuple[str, Mapping[str, Any]]] = []
    for genre in sorted(pages):
        taken = 0
        for result in pages[genre]:
            if taken == quota:
                break
            artist, track_id = str(result.get("artist_id")), str(result.get("id"))
            if not eligible(result) or artist in artists or track_id in ids:
                continue
            artists.add(artist)
            ids.add(track_id)
            chosen.append((genre, result))
            taken += 1
    return chosen


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
        data: bytes = response.read()
    return data


def _pages(client_id: str, genre: str, wanted: int) -> Iterator[Mapping[str, Any]]:
    """Results of one genre, page by page, until ``wanted`` or the end."""
    offset = 0
    while offset < wanted * 4:  # eligibility filters some out; do not page forever
        payload = json.loads(_get(api_url(client_id, genre, offset)))
        headers = payload.get("headers", {})
        if headers.get("status") != "success":
            raise RuntimeError(f"Jamendo API error for {genre!r}: {headers.get('error_message')}")
        results = payload.get("results", [])
        yield from results
        if len(results) < PAGE_SIZE:
            return
        offset += PAGE_SIZE


def main() -> int:
    """Download the tracks and write the manifest."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--count", type=int, default=400)
    args = parser.parse_args()
    client_id = os.environ.get(CLIENT_ID_VARIABLE, "")
    if not client_id:
        print(f"error: set {CLIENT_ID_VARIABLE} (see devportal.jamendo.com)", file=sys.stderr)
        return 2
    quota = -(-args.count // len(GENRES))
    pages = {genre: list(_pages(client_id, genre, quota)) for genre in GENRES}
    chosen = select(pages, quota)[: args.count]
    audio = args.data_dir / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, Mapping[str, Any], Path]] = []
    for n, (genre, result) in enumerate(chosen, start=1):
        track_id = f"{SOURCE}_{result['id']}"
        path = audio / f"{track_id}.mp3"
        if not path.exists():
            partial = path.with_suffix(".part")
            partial.write_bytes(_get(str(result["audiodownload"])))
            partial.rename(path)
            time.sleep(PAUSE_S)
        print(f"[{n}/{len(chosen)}] {track_id} ({genre})")
        rows.append((track_id, genre, result, path))
    unique: list[tuple[str, str, Mapping[str, Any], Path, str]] = []
    seen: set[str] = set()
    for track_id, genre, result, path in rows:
        digest = file_sha256(path)
        if digest not in seen:  # the same audio under two ids is kept once
            seen.add(digest)
            unique.append((track_id, genre, result, path, digest))
    split = split_tracks([(track_id, genre) for track_id, genre, *_ in unique])
    tracks = [
        Track(
            track_id=track_id,
            source=SOURCE,
            source_url=str(result.get("shareurl", "")),
            title=str(result.get("name", "")) or track_id,
            artist=str(result.get("artist_name", "")),
            license=license_name(str(result["license_ccurl"])),
            license_url=str(result["license_ccurl"]),
            duration_s=float(sf.info(str(path)).duration),
            sha256=digest,
            pool=split[track_id][0],
            role=split[track_id][1],
            file=f"audio/{path.name}",
            genre=genre,
        )
        for track_id, genre, result, path, digest in unique
    ]
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(args.manifest, tracks)
    print(f"wrote {len(tracks)} tracks to {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
