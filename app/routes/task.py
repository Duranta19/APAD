"""Processing-task endpoints.

POST /task/summarize is a test harness for the extraction pipeline: it
downloads a PDF from Drive, runs build_multimodal_message, and dumps the
assembled message to a text file under ./output for inspection.

POST /task/analyze runs the real brain end to end: download → LLM analysis
(OpenRouter, with model fallback) → persist the metadata + digest and mark
the paper COMPLETED (or FAILED).
"""

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from googleapiclient.errors import HttpError
from pydantic import BaseModel

from app.models import Paper, ProcessingStatus
from app.routes.drive import _raise_for_drive_error
from app.services import digest, drive, papers, pipeline
from app.services.analyze import AnalysisError, analyze_paper
from app.services.pdf_extract import build_multimodal_message

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/task", tags=["task"])

OUTPUT_DIR = Path("output")

# Keep dumped base64 image data short enough to eyeball.
BASE64_PREVIEW_CHARS = 80


class SummarizeResult(BaseModel):
    file_id: str
    filename: str
    blocks: list[str]
    text_chars: int
    image_count: int
    output_path: str


def _dump_message(message: dict[str, Any], path: Path) -> None:
    """Write the multimodal message to a text file, truncating base64."""
    lines = [f"role: {message['role']}", ""]
    for index, block in enumerate(message["content"], start=1):
        lines.append(f"===== block {index}: {block['type']} =====")
        if block["type"] == "text":
            lines.append(block["text"])
        else:
            data = block.get("data", "")
            lines.append(f"mime_type: {block.get('mime_type')}")
            lines.append(
                f"data ({len(data)} base64 chars): {data[:BASE64_PREVIEW_CHARS]}..."
            )
        lines.append("")
    path.write_text("\n".join(lines))


@router.post("/summarize", response_model=SummarizeResult)
def summarize(
    file_id: str = Query(description="Drive file id of the PDF to process"),
) -> SummarizeResult:
    try:
        content, metadata = drive.download_file(file_id)
    except HttpError as error:
        _raise_for_drive_error(error)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    if metadata.get("mimeType") != "application/pdf":
        raise HTTPException(
            status_code=415,
            detail=f"File is {metadata.get('mimeType')}, expected application/pdf",
        )

    message = build_multimodal_message(content)

    OUTPUT_DIR.mkdir(exist_ok=True)
    output_path = OUTPUT_DIR / f"message_{file_id}.txt"
    _dump_message(message, output_path)

    text_block = message["content"][0]
    return SummarizeResult(
        file_id=file_id,
        filename=metadata.get("name", file_id),
        blocks=[block["type"] for block in message["content"]],
        text_chars=len(text_block["text"]),
        image_count=sum(1 for b in message["content"] if b["type"] == "image"),
        output_path=str(output_path),
    )


@router.post("/process-next")
async def process_next() -> dict[str, Any]:
    """Run the full pipeline for the next paper: analyze, then email its digest.

    Claims the oldest PENDING paper (FIFO), analyzes and stores it, and — if it
    completed successfully — sends the digest email. Returns status "empty"
    when the queue is empty.
    """
    # process_next is blocking (sync LLM + Mongo); keep the event loop free.
    paper = await asyncio.to_thread(pipeline.process_next)
    if paper is None:
        return {"status": "empty", "paper": None, "digest": None}

    result: dict[str, Any] = {
        "status": paper.status.value,
        "paper": paper.model_dump(mode="json"),
        "digest": None,
    }

    # Only email when the paper actually completed; a FAILED paper stays
    # queued-as-failed and nothing is sent.
    if paper.status == ProcessingStatus.COMPLETED:
        try:
            sent = await digest.send_pending_digest()
            if sent is not None:
                result["digest"] = sent.model_dump(mode="json")
        except RuntimeError as error:  # missing SMTP / recipient config
            result["digest_error"] = str(error)

    return result


@router.post("/send-digest")
async def send_digest() -> dict[str, Any]:
    """Email all unsent COMPLETED papers as one digest.

    Returns the recorded digest, or status "empty" when there's nothing to send.
    """
    try:
        result = await digest.send_pending_digest()
    except RuntimeError as error:  # missing config (recipients / SMTP creds)
        raise HTTPException(status_code=400, detail=str(error))
    if result is None:
        return {"status": "empty", "digest": None}
    return {"status": "sent", "digest": result.model_dump(mode="json")}


@router.post("/analyze", response_model=Paper)
def analyze(
    file_id: str = Query(description="Drive file id of the PDF to analyze"),
) -> Paper:
    """Download, analyze, and persist one paper. Returns the COMPLETED paper."""
    try:
        content, metadata = drive.download_file(file_id)
    except HttpError as error:
        _raise_for_drive_error(error)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    if metadata.get("mimeType") != "application/pdf":
        raise HTTPException(
            status_code=415,
            detail=f"File is {metadata.get('mimeType')}, expected application/pdf",
        )

    # Make sure the paper is tracked, then mark it in-flight so concurrent
    # callers and the UI see PROCESSING.
    papers.upsert_pending(metadata)
    papers.set_status(file_id, ProcessingStatus.PROCESSING)

    try:
        paper_metadata, paper_analysis = analyze_paper(content)
    except AnalysisError as error:
        papers.set_status(file_id, ProcessingStatus.FAILED, error=str(error))
        raise HTTPException(status_code=502, detail=f"Analysis failed: {error}")
    except Exception as error:  # noqa: BLE001 - record the failure, then surface it
        logger.exception("Analysis of %s failed", file_id)
        papers.set_status(file_id, ProcessingStatus.FAILED, error=str(error))
        raise HTTPException(
            status_code=502, detail=f"LLM analysis failed: {error}"
        )

    paper = papers.save_analysis(file_id, paper_metadata, paper_analysis)
    if paper is None:
        raise HTTPException(
            status_code=404, detail="Paper not found after analysis"
        )
    return paper
