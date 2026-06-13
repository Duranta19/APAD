"""Processing-task endpoints.

POST /task/summarize is currently a test harness for the extraction
pipeline: it downloads a PDF from Drive, runs build_multimodal_message,
and dumps the assembled message to a text file under ./output so the
result can be inspected before the LLM step is wired in.
"""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from googleapiclient.errors import HttpError
from pydantic import BaseModel

from app.routes.drive import _raise_for_drive_error
from app.services import drive
from app.services.pdf_extract import build_multimodal_message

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
