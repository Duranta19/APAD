"""Papers API: browse tracked papers and trigger a Drive sync on demand.

The daily scheduled job is the normal way papers enter the collection;
POST /papers/sync runs the same routine immediately for testing or a
manual refresh.
"""

from fastapi import APIRouter, HTTPException, Query
from googleapiclient.errors import HttpError

from app.models import Paper, ProcessingStatus
from app.routes.drive import _raise_for_drive_error
from app.services import papers, sync

router = APIRouter(prefix="/papers", tags=["papers"])


@router.get("", response_model=list[Paper])
def list_papers(
    status: ProcessingStatus | None = Query(default=None, description="Filter by processing status"),
    limit: int = Query(default=50, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
) -> list[Paper]:
    return papers.list_papers(status=status, limit=limit, skip=skip)


@router.get("/stats")
def stats() -> dict[str, int]:
    """Document counts per processing status."""
    return {
        "total": papers.count_papers(),
        **{s.value: papers.count_papers(status=s) for s in ProcessingStatus},
    }


@router.get("/{paper_id}", response_model=Paper)
def get_paper(paper_id: str) -> Paper:
    paper = papers.get_paper(paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


@router.post("/sync")
def trigger_sync(
    folder_id: str | None = Query(default=None, description="Drive folder to sync; defaults to GDRIVE_FOLDER_ID"),
) -> dict[str, int]:
    """Run the Drive→DB sync now, storing new PDFs as pending papers."""
    try:
        return sync.sync_drive_folder(folder_id=folder_id)
    except HttpError as error:
        _raise_for_drive_error(error)
