"""Repository for the `papers` collection.

All access to paper documents goes through here so the routes and the
scheduled job share one consistent view of the data. PyMongo calls are
synchronous; FastAPI runs sync endpoints in a threadpool.
"""

from typing import Any

from pymongo import ReturnDocument

from app import database
from app.models import Paper, ProcessingStatus
from app.models.paper import utcnow


def upsert_pending(file: dict[str, Any]) -> bool:
    """Insert a Drive file as a pending paper if it isn't tracked yet.

    Keyed on drive_file_id (unique index). Existing papers are left
    untouched so a re-sync never resets status or clobbers analysis.
    Returns True if a new paper was inserted.
    """
    now = utcnow()
    result = database.papers().update_one(
        {"drive_file_id": file["id"]},
        {
            "$setOnInsert": {
                "drive_file_id": file["id"],
                "filename": file.get("name", file["id"]),
                "mime_type": file.get("mimeType", "application/pdf"),
                "size": int(file["size"]) if file.get("size") is not None else None,
                "web_view_link": file.get("webViewLink"),
                "status": ProcessingStatus.PENDING.value,
                "error": None,
                "paper_metadata": None,
                "analysis": None,
                "email_sent": False,
                "email_sent_at": None,
                "created_at": now,
                "updated_at": now,
                "processed_at": None,
            }
        },
        upsert=True,
    )
    return result.upserted_id is not None


def list_papers(
    status: ProcessingStatus | None = None,
    limit: int = 50,
    skip: int = 0,
) -> list[Paper]:
    query: dict[str, Any] = {}
    if status is not None:
        query["status"] = status.value
    cursor = (
        database.papers()
        .find(query)
        .sort("created_at", -1)
        .skip(skip)
        .limit(limit)
    )
    return [Paper.model_validate(doc) for doc in cursor]


def count_papers(status: ProcessingStatus | None = None) -> int:
    query: dict[str, Any] = {}
    if status is not None:
        query["status"] = status.value
    return database.papers().count_documents(query)


def get_paper(paper_id: str) -> Paper | None:
    from bson import ObjectId
    from bson.errors import InvalidId

    try:
        oid = ObjectId(paper_id)
    except (InvalidId, TypeError):
        return None
    doc = database.papers().find_one({"_id": oid})
    return Paper.model_validate(doc) if doc else None


def set_status(
    drive_file_id: str,
    status: ProcessingStatus,
    error: str | None = None,
) -> Paper | None:
    """Update a paper's status, stamping processed_at on terminal states."""
    update: dict[str, Any] = {"status": status.value, "updated_at": utcnow()}
    if error is not None:
        update["error"] = error
    if status in (ProcessingStatus.COMPLETED, ProcessingStatus.FAILED):
        update["processed_at"] = utcnow()
    doc = database.papers().find_one_and_update(
        {"drive_file_id": drive_file_id},
        {"$set": update},
        return_document=ReturnDocument.AFTER,
    )
    return Paper.model_validate(doc) if doc else None
