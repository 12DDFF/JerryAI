"""Fetch cast list + headshots for a movie from public databases.

Primary: TMDB (structured, has profile photos).
Fallback: Douban (better for Chinese movies, character names in Chinese).
"""
import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests

from jerry import config

TMDB_BASE = "https://api.themoviedb.org/3"
TMDB_IMG_BASE = "https://image.tmdb.org/t/p/original"


def _safe_print(*args, **kwargs):
    """print() that never raises on Windows cp1252 stdout with Chinese chars."""
    import sys
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        # Fall back to ASCII-safe output
        try:
            sys.stdout.buffer.write(
                (" ".join(str(a) for a in args) + "\n").encode("utf-8", errors="replace")
            )
        except Exception:
            pass


def _tmdb_request(path, **params):
    """GET request to TMDB API with the key injected."""
    key = getattr(config, "_saved", {}).get("tmdb_api_key") or os.getenv("TMDB_API_KEY")
    if not key:
        # Try loading from settings.json directly
        settings = Path(__file__).resolve().parent.parent.parent / "settings.json"
        if settings.exists():
            key = json.loads(settings.read_text(encoding="utf-8")).get("tmdb_api_key")
    if not key:
        raise RuntimeError("TMDB_API_KEY not configured")
    params["api_key"] = key
    r = requests.get(f"{TMDB_BASE}{path}", params=params, timeout=15)
    r.raise_for_status()
    return r.json()


def search_tmdb(movie_name, year=None):
    """Search TMDB for a movie by name (and optional year).

    Returns the best match's TMDB movie_id or None.
    """
    results = _tmdb_request("/search/movie", query=movie_name, year=year,
                            language="zh-CN").get("results", [])
    if not results and year:
        # Retry without year
        results = _tmdb_request("/search/movie", query=movie_name,
                                language="zh-CN").get("results", [])
    if not results:
        # Retry in English
        results = _tmdb_request("/search/movie", query=movie_name,
                                language="en-US").get("results", [])
    if not results:
        return None
    # Best match = first result (TMDB sorts by popularity/relevance)
    return results[0]


def get_tmdb_cast(movie_id, max_cast=30):
    """Get cast list for a TMDB movie_id, with profile image URLs.

    Per-person image-list fetches run concurrently (TMDB allows ~40 req/s per
    key, we use 8) instead of one-at-a-time. Cuts this step from ~5s to <1s.
    """
    from concurrent.futures import ThreadPoolExecutor
    credits = _tmdb_request(f"/movie/{movie_id}/credits", language="zh-CN")
    cast = credits.get("cast", [])[:max_cast]

    def _fetch_more_images(cast_entry):
        """Returns (cast_entry, extra_urls)."""
        person_id = cast_entry.get("id")
        if not person_id:
            return cast_entry, []
        try:
            imgs = _tmdb_request(f"/person/{person_id}/images").get("profiles", [])
            profile = cast_entry.get("profile_path")
            return cast_entry, [
                f"{TMDB_IMG_BASE}{img['file_path']}"
                for img in imgs[:4]
                if img.get("file_path") and img["file_path"] != profile
            ]
        except Exception:
            return cast_entry, []

    with ThreadPoolExecutor(max_workers=8) as ex:
        extras = list(ex.map(_fetch_more_images, cast))

    result = []
    for c, extra_urls in extras:
        profile = c.get("profile_path")
        image_urls = []
        if profile:
            image_urls.append(f"{TMDB_IMG_BASE}{profile}")
        image_urls.extend(extra_urls)
        result.append({
            "actor": c.get("name", ""),
            "character": c.get("character", ""),
            "image_urls": image_urls,
            "tmdb_person_id": c.get("id"),
        })
    return result


def fetch_cast(movie_name, year=None, out_dir=None):
    """Top-level: search TMDB, get cast with image URLs, download headshots.

    Args:
        movie_name: movie title (Chinese or English)
        year: optional release year (improves match accuracy)
        out_dir: directory to download headshots into

    Returns:
        list of cast records with local headshot paths:
        [{actor, character, headshot_paths: [...]}]
    """
    if out_dir is None:
        out_dir = Path("cast_headshots")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    movie = search_tmdb(movie_name, year=year)
    if not movie:
        raise RuntimeError(
            f"TMDB could not find movie '{movie_name}' (year={year})"
        )
    movie_id = movie["id"]
    _safe_print(f"[cast] matched TMDB movie id={movie_id} '{movie.get('title')}' ({movie.get('release_date','?')})")

    cast = get_tmdb_cast(movie_id)
    _safe_print(f"[cast] {len(cast)} cast members returned")

    # Download headshots — each (cast, image) is independent. Run all in a
    # thread pool; network-bound, ~8x speedup on a typical 30-cast movie.
    from concurrent.futures import ThreadPoolExecutor

    download_jobs = []  # (cast_entry, i, url, person_dir)
    for c in cast:
        safe = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", c["actor"])[:40] or "unknown"
        person_dir = out_dir / safe
        person_dir.mkdir(exist_ok=True)
        c["_person_dir"] = person_dir
        c["headshot_paths"] = []
        for i, url in enumerate(c["image_urls"]):
            download_jobs.append((c, i, url, person_dir))

    def _download_one(job):
        c, i, url, person_dir = job
        try:
            r = requests.get(url, timeout=15)
            if r.ok:
                p = person_dir / f"img_{i}.jpg"
                p.write_bytes(r.content)
                return c, str(p)
        except Exception:
            pass
        return c, None

    with ThreadPoolExecutor(max_workers=8) as ex:
        for c_ref, saved_path in ex.map(_download_one, download_jobs):
            if saved_path:
                c_ref["headshot_paths"].append(saved_path)

    for c in cast:
        c.pop("_person_dir", None)

    cast_path = out_dir / "cast.json"
    cast_path.write_text(
        json.dumps(cast, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _safe_print(f"[cast] saved → {cast_path}")
    return cast
