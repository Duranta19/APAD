"""Sync PDFs from the configured Drive folder into the papers collection.

This is what the daily scheduled job runs: it walks every PDF in the
folder and records any not-yet-tracked file as a pending paper. It does
not download or analyze anything — that is a later stage in the pipeline.
"""

import logging
from typing import Any

from app.services import drive, papers

logger = logging.getLogger(__name__)

PDF_MIME_TYPE = "application/pdf"


def sync_drive_folder(folder_id: str | None = None) -> dict[str, int]:
    """List all PDFs in the folder and store new ones as pending papers.

    Returns counts: {"seen": N, "added": M} where added is the number of
    newly-tracked papers (existing ones are left as-is).
    """
    seen = 0
    added = 0
    page_token: str | None = None

    while True:
        response: dict[str, Any] = drive.list_files(
            folder_id=folder_id,
            page_size=100,
            page_token=page_token,
            mime_type=PDF_MIME_TYPE,
        )
        for file in response.get("files", []):
            seen += 1
            if papers.upsert_pending(file):
                added += 1
        page_token = response.get("nextPageToken")
        if not page_token:
            break

    logger.info("Drive sync complete: %d seen, %d new papers added", seen, added)
    return {"seen": seen, "added": added}
