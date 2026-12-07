"""Movie release alerts: email when a watched movie starts showing.

Polls the Star Cineplex catalog (api.kichole.com) for active listings, picks
out watched movies that have been released, and emails each one exactly once.
Notified slugs are recorded in the movie_alerts collection, so an external
cron can call this as often as it likes without repeating an alert.

A movie matches when:
    (slug in MOVIE_ALERT_SLUGS or title.en in MOVIE_ALERT_TITLES)
    and (releaseClassification == "Released" or isNowShowing is true)

Env:
    MOVIE_ALERT_SLUGS       comma-separated slugs   (default avengers-doomsday)
    MOVIE_ALERT_TITLES      comma-separated English titles, case-insensitive
                            (default Avengers: Doomsday)
    MOVIE_ALERT_RECIPIENTS  comma-separated emails  (default: digest recipients)
"""

import html
import logging
import os
from datetime import UTC, datetime
from typing import Any

import httpx
from pymongo.errors import DuplicateKeyError

from app import database
from app.services import digest, email

logger = logging.getLogger(__name__)

CATALOG_URL = "https://api.kichole.com/catalog/api/movies"
SITE_URL = "https://starcineplex.com"

_HEADERS = {
    "accept": "application/json",
    "origin": SITE_URL,
    "referer": f"{SITE_URL}/",
    "user-agent": (
        "Mozilla/5.0 (Linux; Android 16) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Mobile Safari/537.36"
    ),
}


def _csv(name: str, default: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


WATCH_SLUGS = {s.lower() for s in _csv("MOVIE_ALERT_SLUGS", "avengers-doomsday")}
WATCH_TITLES = {t.casefold() for t in _csv("MOVIE_ALERT_TITLES", "Avengers: Doomsday")}


def _recipients() -> list[str]:
    return _csv("MOVIE_ALERT_RECIPIENTS", "") or digest._recipients()


def _title(movie: dict[str, Any]) -> str:
    title = movie.get("title") or {}
    return (title.get("en") if isinstance(title, dict) else str(title)) or ""


def is_watched(movie: dict[str, Any]) -> bool:
    slug = (movie.get("slug") or "").lower()
    return slug in WATCH_SLUGS or _title(movie).casefold() in WATCH_TITLES


def is_released(movie: dict[str, Any]) -> bool:
    return (
        movie.get("releaseClassification") == "Released"
        or movie.get("isNowShowing") is True
    )


async def fetch_active_movies() -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=30, headers=_HEADERS) as client:
        response = await client.get(CATALOG_URL, params={"listing": "active"})
        response.raise_for_status()
        data = response.json()
    if not isinstance(data, list):
        raise ValueError(f"Unexpected catalog response type: {type(data).__name__}")
    return data


def _already_notified(slugs: list[str]) -> set[str]:
    cursor = database.movie_alerts().find({"slug": {"$in": slugs}}, {"slug": 1})
    return {doc["slug"] for doc in cursor}


def _record(movie: dict[str, Any], recipients: list[str]) -> None:
    try:
        database.movie_alerts().insert_one(
            {
                "slug": movie.get("slug"),
                "title": _title(movie),
                "release_classification": movie.get("releaseClassification"),
                "is_now_showing": movie.get("isNowShowing"),
                "recipients": recipients,
                "notified_at": datetime.now(UTC),
            }
        )
    except DuplicateKeyError:  # a concurrent run got there first
        pass


def build_email(movie: dict[str, Any]) -> tuple[str, str]:
    """Return (subject, html_body) for one released movie."""
    e = lambda v: html.escape(str(v)) if v not in (None, "") else ""  # noqa: E731
    title = _title(movie)
    synopsis = (movie.get("synopsis") or {}).get("en", "")
    rows = [
        ("Status", movie.get("releaseClassification")),
        ("Now showing", "Yes" if movie.get("isNowShowing") else "No"),
        ("Bangladesh release", movie.get("localReleaseDate")),
        ("Worldwide release", movie.get("releaseDate")),
        ("Runtime", f"{movie['duration']} min" if movie.get("duration") else None),
        ("Formats", ", ".join(movie.get("formats") or [])),
        ("Certificate", movie.get("certificate")),
    ]
    table = "".join(
        f'<tr><td style="color:#666;padding:2px 12px 2px 0">{k}</td>'
        f"<td><strong>{e(v)}</strong></td></tr>"
        for k, v in rows
        if v
    )
    poster = (
        f'<img src="{e(movie["posterUrl"])}" alt="" '
        'style="max-width:240px;border-radius:8px;margin-bottom:12px">'
        if movie.get("posterUrl")
        else ""
    )
    trailer = (
        f'<p><a href="{e(movie["trailerUrl"])}">Watch the trailer →</a></p>'
        if movie.get("trailerUrl")
        else ""
    )
    body = (
        '<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;'
        'max-width:600px;margin:0 auto;color:#222;line-height:1.5">'
        f"<h2>🎬 {e(title)} is now showing</h2>{poster}"
        f"<table>{table}</table>"
        f"<p>{e(synopsis)}</p>{trailer}"
        f'<p><a href="{SITE_URL}">Book tickets at Star Cineplex →</a></p>'
        '<hr><p style="color:#999;font-size:12px">Sent by APAD movie alerts.</p>'
        "</div>"
    )
    return f"🎬 Now showing: {title}", body


async def check_releases(dry_run: bool = False) -> dict[str, Any]:
    """Fetch the catalog, and email each newly released watched movie once."""
    movies = await fetch_active_movies()
    watched = [m for m in movies if is_watched(m)]
    released = [m for m in watched if is_released(m)]
    notified = _already_notified([m["slug"] for m in released if m.get("slug")])
    to_send = [m for m in released if m.get("slug") not in notified]

    summary: dict[str, Any] = {
        "watched": [
            {
                "slug": m.get("slug"),
                "title": _title(m),
                "release_classification": m.get("releaseClassification"),
                "is_now_showing": m.get("isNowShowing"),
            }
            for m in watched
        ],
        "already_notified": sorted(notified),
        "sent": [],
        "dry_run": dry_run,
    }
    if dry_run or not to_send:
        summary["would_send" if dry_run else "sent"] = [m["slug"] for m in to_send]
        return summary

    recipients = _recipients()
    for movie in to_send:
        subject, body = build_email(movie)
        logger.info("Movie alert: emailing %s to %s", movie["slug"], recipients)
        await email.send_message(recipients, subject, body)
        # Record only after a successful send, so a failure retries next run.
        _record(movie, recipients)
        summary["sent"].append(movie["slug"])
    return summary
