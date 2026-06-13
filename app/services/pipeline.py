"""Process the pending-paper queue: claim → download → analyze → store.

This is the orchestrator that ties the brain to the queue. One execution
handles exactly one paper: it claims the oldest PENDING paper (FIFO),
downloads the PDF from Drive, runs the LLM analysis, and persists the result
— marking the paper COMPLETED or FAILED.

The paper is claimed atomically (claim_next_pending flips it to PROCESSING in
the same op that selects it), so re-entrant or concurrent runs can't
double-process the same paper.
"""

import logging

from app.models import Paper, ProcessingStatus
from app.services import drive, papers
from app.services.analyze import analyze_paper

logger = logging.getLogger(__name__)


def _process_paper(paper: Paper) -> Paper:
    """Run one already-claimed (PROCESSING) paper end to end.

    Downloads the PDF, analyzes it, stores the metadata + analysis, and
    returns the COMPLETED paper. Raises on any failure — process_next marks
    the paper FAILED.
    """
    content, _ = drive.download_file(paper.drive_file_id)
    metadata, analysis = analyze_paper(content)
    result = papers.save_analysis(paper.drive_file_id, metadata, analysis)
    if result is None:
        # Paper vanished mid-flight (deleted between claim and save).
        raise RuntimeError(f"Paper {paper.drive_file_id} disappeared during analysis")
    return result


def process_next() -> Paper | None:
    """Process the single oldest PENDING paper (FIFO), if any.

    Returns the resulting paper — COMPLETED on success, FAILED if analysis
    raised — or None when the queue is empty.
    """
    paper = papers.claim_next_pending()
    if paper is None:
        logger.info("Pipeline: no pending papers to process")
        return None

    logger.info("Pipeline: processing paper %s (%s)", paper.id, paper.filename)
    try:
        result = _process_paper(paper)
        logger.info("Pipeline: completed paper %s", paper.id)
        return result
    except Exception as error:  # noqa: BLE001 - record the failure, don't crash the caller
        logger.exception("Pipeline: failed to process paper %s", paper.drive_file_id)
        return papers.set_status(
            paper.drive_file_id, ProcessingStatus.FAILED, error=str(error)
        )
