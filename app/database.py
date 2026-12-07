"""MongoDB connection and schema migration.

PyMongo's MongoClient is thread-safe and pools connections, so a single
cached client is shared across the app (FastAPI runs sync endpoints in a
threadpool).

MongoDB is schemaless, so "migration" here means ensuring indexes — which
is idempotent and safe to run on every startup. It can also be run
manually:

    uv run python -m app.database
"""

import os
from functools import lru_cache

from pymongo import ASCENDING, DESCENDING, IndexModel, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "apad")

PAPERS_COLLECTION = "papers"
DIGESTS_COLLECTION = "digests"
MOVIE_ALERTS_COLLECTION = "movie_alerts"


@lru_cache(maxsize=1)
def get_client() -> MongoClient:
    return MongoClient(MONGODB_URI, tz_aware=True)


def get_db() -> Database:
    return get_client()[MONGODB_DB]


def papers() -> Collection:
    return get_db()[PAPERS_COLLECTION]


def digests() -> Collection:
    return get_db()[DIGESTS_COLLECTION]


def movie_alerts() -> Collection:
    return get_db()[MOVIE_ALERTS_COLLECTION]


def close_client() -> None:
    get_client().close()
    get_client.cache_clear()


def init_db() -> dict[str, list[str]]:
    """Create collections' indexes. Idempotent; returns indexes per collection."""
    papers_indexes = papers().create_indexes(
        [
            # One document per Drive file; sync must not duplicate papers.
            IndexModel([("drive_file_id", ASCENDING)], unique=True),
            IndexModel([("status", ASCENDING), ("created_at", DESCENDING)]),
            # Digest sender queries: completed papers not yet emailed.
            IndexModel([("email_sent", ASCENDING), ("status", ASCENDING)]),
        ]
    )
    digests_indexes = digests().create_indexes(
        [
            IndexModel([("sent_at", DESCENDING)]),
        ]
    )
    # Superseded by the per-day index below; a unique slug-only index would
    # reject the second day's alert record.
    if "slug_1" in movie_alerts().index_information():
        movie_alerts().drop_index("slug_1")
    movie_alerts_indexes = movie_alerts().create_indexes(
        [
            # One alert per movie per Bangladesh day; repeated cron runs within
            # the day must not re-email.
            IndexModel(
                [("slug", ASCENDING), ("notified_date", ASCENDING)], unique=True
            ),
        ]
    )
    return {
        PAPERS_COLLECTION: papers_indexes,
        DIGESTS_COLLECTION: digests_indexes,
        MOVIE_ALERTS_COLLECTION: movie_alerts_indexes,
    }


if __name__ == "__main__":
    created = init_db()
    for collection, indexes in created.items():
        print(f"{collection}: {', '.join(indexes)}")
