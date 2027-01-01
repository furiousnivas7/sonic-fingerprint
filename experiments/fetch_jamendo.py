"""Build the Phase 10 evaluation dataset from Jamendo (OD-07; docs/08 section 6).

Downloads Creative-Commons tracks whose artists allow downloads, one track per artist,
spread evenly over Jamendo's genre tags, into ``<data-dir>/audio/``; records each
track's licence, measured duration and SHA-256; assigns pools and roles with the seeded
split (``evaluation.dataset.split_tracks``); and writes the manifest.

"One track per artist" compares :func:`artist_key` as well as Jamendo's artist id: one
musician can hold two accounts ("Josh Woodward" and "Josh Woodward (Instrumental
Versions)"), and their songs would not be independent. ``--rebuild`` applies the same
rules to an existing manifest without the network (no client id needed).

The Jamendo client id is read from the ``JAMENDO_CLIENT_ID`` environment variable. It is
never printed, logged, or written to the manifest. Register one at
https://devportal.jamendo.com (free for non-commercial use).

Usage::

    export JAMENDO_CLIENT_ID=...
    python experiments/fetch_jamendo.py --data-dir ~/dev/sonic-fingerprint-data
        --manifest data/manifests/tracks.csv --count 400   # one command line

The audio stays outside the repository (docs/08 section 6.7); only the manifest is
committed. The package itself never uses the network (NFR-05): this script does.
Re-running it skips files already downloaded, but asks the API for the track list
again, which may have changed since.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import http.client
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import soundfile as sf

from sonic_fingerprint.evaluation.dataset import (
    Track,
    file_sha256,
    load_manifest,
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
ATTEMPTS = 4  # per request; a network hiccup should not end a three-hour download
RETRY_WAIT_S = 5.0  # before the first retry, doubling after each failure
USER_AGENT = "sonic-fingerprint-evaluation/0.1"  # generic: no personal details
CLIENT_ID_VARIABLE = "JAMENDO_CLIENT_ID"
SOURCE = "jamendo"

_LICENCE = re.compile(r"creativecommons\.org/(licenses|publicdomain)/([a-z-]+)/([0-9.]+)")
_BRACKETED = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_NOT_WORD = re.compile(r"[\W_]+")


def artist_key(name: str) -> str:
    """The name used to keep one track per artist, whichever account published it.

    Unescapes HTML (the API sends ``&amp;``), folds case and Unicode forms, drops
    bracketed asides such as ``(Instrumental Versions)``, and keeps letters and digits of
    any script. A name that is only brackets keeps their text. ``""`` means no artist.
    """
    text = unicodedata.normalize("NFKC", html.unescape(name)).casefold()
    key = _NOT_WORD.sub(" ", _BRACKETED.sub(" ", text)).strip()
    return key or _NOT_WORD.sub(" ", text).strip()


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

    An artist is its Jamendo id and its :func:`artist_key`; a track repeating either is
    skipped.

    Args:
        pages: Genre to its API results, in the API's order.
        quota: Tracks wanted per genre.

    Returns:
        ``(genre, result)`` pairs, genres in sorted order.
    """
    artists: set[str] = set()
    names: set[str] = set()
    ids: set[str] = set()
    chosen: list[tuple[str, Mapping[str, Any]]] = []
    for genre in sorted(pages):
        taken = 0
        for result in pages[genre]:
            if taken == quota:
                break
            artist, track_id = str(result.get("artist_id")), str(result.get("id"))
            name = artist_key(str(result.get("artist_name", "")))
            if not eligible(result) or artist in artists or name in names or track_id in ids:
                continue
            artists.add(artist)
            if name:
                names.add(name)
            ids.add(track_id)
            chosen.append((genre, result))
            taken += 1
    return chosen


def curate(tracks: Iterable[Track]) -> tuple[list[Track], list[str]]:
    """Unescape text, keep one track per recording and per artist, and assign pools.

    Tracks are taken in the given order. A track is left out when its SHA-256 (the same
    audio under two ids) or its :func:`artist_key` was already kept. Pools and roles are
    then recomputed with ``split_tracks`` over the tracks kept.

    Args:
        tracks: Candidate tracks; their pools and roles are ignored.

    Returns:
        The tracks kept, and one line for each track left out saying why.
    """
    kept: list[Track] = []
    left_out: list[str] = []
    by_digest: dict[str, str] = {}
    by_name: dict[str, str] = {}
    for track in tracks:
        track = dataclasses.replace(
            track, title=html.unescape(track.title), artist=html.unescape(track.artist)
        )
        name = artist_key(track.artist)
        if track.sha256 in by_digest:
            left_out.append(f"{track.track_id}: same audio as {by_digest[track.sha256]}")
            continue
        if name and name in by_name:
            left_out.append(f"{track.track_id}: same artist as {by_name[name]} ({track.artist})")
            continue
        by_digest[track.sha256] = track.track_id
        if name:
            by_name[name] = track.track_id
        kept.append(track)
    split = split_tracks([(track.track_id, track.genre) for track in kept])
    return [
        dataclasses.replace(track, pool=split[track.track_id][0], role=split[track.track_id][1])
        for track in kept
    ], left_out


def _write(manifest: Path, candidates: Iterable[Track]) -> None:
    tracks, left_out = curate(candidates)
    for line in left_out:
        print(f"left out {line}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest, tracks)
    print(f"wrote {len(tracks)} tracks to {manifest}")


NETWORK_ERRORS = (OSError, http.client.HTTPException)
"""Timeouts, dropped connections, HTTP errors (``urllib.error.URLError`` is an ``OSError``)."""


def _get(url: str) -> bytes:
    """Fetch ``url``, retrying network failures ``ATTEMPTS`` times with a doubling wait."""
    wait = RETRY_WAIT_S
    for attempt in range(1, ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                data: bytes = response.read()
            return data
        except NETWORK_ERRORS:
            if attempt == ATTEMPTS:
                raise
            time.sleep(wait)
            wait *= 2
    raise AssertionError("unreachable")  # pragma: no cover


def _download(url: str, path: Path) -> str | None:
    """Save ``url`` at ``path`` through a ``.part`` file; the failure's text, or ``None``."""
    partial = path.with_suffix(".part")
    try:
        partial.write_bytes(_get(url))
    except NETWORK_ERRORS as error:
        partial.unlink(missing_ok=True)
        return f"{type(error).__name__}: {error}"
    partial.rename(path)
    return None


class JamendoError(RuntimeError):
    """The Jamendo API answered with an error (for example, an unknown client id)."""


def _pages(client_id: str, genre: str, wanted: int) -> Iterator[Mapping[str, Any]]:
    """Results of one genre, page by page, until ``wanted`` or the end."""
    offset = 0
    while offset < wanted * 4:  # eligibility filters some out; do not page forever
        payload = json.loads(_get(api_url(client_id, genre, offset)))
        headers = payload.get("headers", {})
        if headers.get("status") != "success":
            raise JamendoError(f"Jamendo API error for {genre!r}: {headers.get('error_message')}")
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
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="re-apply the selection rules to --manifest itself; no network, no download",
    )
    args = parser.parse_args()
    if args.rebuild:
        # genres in sorted order, as select takes them; the API's order is not kept
        existing = sorted(load_manifest(args.manifest), key=lambda t: (t.genre, t.track_id))
        _write(args.manifest, existing)
        return 0
    client_id = os.environ.get(CLIENT_ID_VARIABLE, "")
    if not client_id:
        print(f"error: set {CLIENT_ID_VARIABLE} (see devportal.jamendo.com)", file=sys.stderr)
        return 2
    quota = -(-args.count // len(GENRES))
    print(f"listing tracks in {len(GENRES)} genres ...")
    try:
        pages = {genre: list(_pages(client_id, genre, quota)) for genre in GENRES}
    except JamendoError as error:
        print(f"error: {error}", file=sys.stderr)
        print(
            f"hint: {CLIENT_ID_VARIABLE} must hold your Client ID from devportal.jamendo.com",
            file=sys.stderr,
        )
        return 3
    except NETWORK_ERRORS as error:
        print(f"error: could not reach Jamendo: {type(error).__name__}: {error}", file=sys.stderr)
        return 4
    chosen = select(pages, quota)[: args.count]
    audio = args.data_dir / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, Mapping[str, Any], Path]] = []
    failed = 0
    for n, (genre, result) in enumerate(chosen, start=1):
        track_id = f"{SOURCE}_{result['id']}"
        path = audio / f"{track_id}.mp3"
        if not path.exists():
            problem = _download(str(result["audiodownload"]), path)
            time.sleep(PAUSE_S)
            if problem is not None:
                failed += 1
                print(f"[{n}/{len(chosen)}] {track_id} skipped after {ATTEMPTS} tries: {problem}")
                continue
        print(f"[{n}/{len(chosen)}] {track_id} ({genre})")
        rows.append((track_id, genre, result, path))
    if failed:
        print(f"{failed} tracks could not be downloaded; run again to retry them")
    candidates = [
        Track(
            track_id=track_id,
            source=SOURCE,
            source_url=str(result.get("shareurl", "")),
            title=str(result.get("name", "")) or track_id,
            artist=str(result.get("artist_name", "")),
            license=license_name(str(result["license_ccurl"])),
            license_url=str(result["license_ccurl"]),
            duration_s=float(sf.info(str(path)).duration),
            sha256=file_sha256(path),
            pool="dev",  # replaced by curate
            role="library",
            file=f"audio/{path.name}",
            genre=genre,
        )
        for track_id, genre, result, path in rows
    ]
    _write(args.manifest, candidates)
    return 0


if __name__ == "__main__":
    sys.exit(main())
