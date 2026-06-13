"""Repository for the `papers` collection.

All access to paper documents goes through here so the routes and the
scheduled job share one consistent view of the data. PyMongo calls are
synchronous; FastAPI runs sync endpoints in a threadpool.
"""

from typing import Any

from pymongo import ReturnDocument

from app import database
from app.models import Digest, Paper, PaperAnalysis, PaperMetadata, ProcessingStatus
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


def claim_next_pending() -> Paper | None:
    """Atomically grab the oldest PENDING paper and mark it PROCESSING.

    FIFO by created_at. The find-and-update is a single atomic op, so two
    workers (or a re-entrant scheduler run) can never claim the same paper.
    Returns the claimed paper (now PROCESSING), or None if the queue is empty.
    """
    now = utcnow()
    doc = database.papers().find_one_and_update(
        {"status": ProcessingStatus.PENDING.value},
        {"$set": {"status": ProcessingStatus.PROCESSING.value, "updated_at": now}},
        sort=[("created_at", 1)],
        return_document=ReturnDocument.AFTER,
    )
    return Paper.model_validate(doc) if doc else None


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


def list_unsent_completed(limit: int = 50) -> list[Paper]:
    """Completed papers not yet included in a digest email, oldest first."""
    cursor = (
        database.papers()
        .find({"status": ProcessingStatus.COMPLETED.value, "email_sent": False})
        .sort("processed_at", 1)
        .limit(limit)
    )
    return [Paper.model_validate(doc) for doc in cursor]


def mark_emailed(drive_file_ids: list[str]) -> int:
    """Flag papers as included in a sent digest. Returns the modified count."""
    if not drive_file_ids:
        return 0
    now = utcnow()
    result = database.papers().update_many(
        {"drive_file_id": {"$in": drive_file_ids}},
        {"$set": {"email_sent": True, "email_sent_at": now, "updated_at": now}},
    )
    return result.modified_count


def record_digest(recipients: list[str], subject: str, paper_ids: list[str]) -> Digest:
    """Persist a record of one sent digest email."""
    digest = Digest(recipients=recipients, subject=subject, paper_ids=paper_ids)
    result = database.digests().insert_one(digest.to_mongo())
    digest.id = str(result.inserted_id)
    return digest


def save_analysis(
    drive_file_id: str,
    metadata: PaperMetadata,
    analysis: PaperAnalysis,
) -> Paper | None:
    """Store a completed analysis and mark the paper COMPLETED.

    Writes the metadata + analysis artifacts, clears any prior error, and
    stamps processed_at. Returns the updated paper, or None if no paper
    matches the drive_file_id.
    """
    now = utcnow()
    doc = database.papers().find_one_and_update(
        {"drive_file_id": drive_file_id},
        {
            "$set": {
                "paper_metadata": metadata.model_dump(),
                "analysis": analysis.model_dump(),
                "status": ProcessingStatus.COMPLETED.value,
                "error": None,
                "updated_at": now,
                "processed_at": now,
            }
        },
        return_document=ReturnDocument.AFTER,
    )
    return Paper.model_validate(doc) if doc else None
