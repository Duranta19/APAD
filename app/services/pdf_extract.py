"""PDF -> multimodal LLM message assembly.

Manual extraction pipeline:
  1. pdfplumber pulls text and tables page by page (tables rendered as
     markdown so the LLM can read their structure).
  2. PyMuPDF pulls the embedded images as raw bytes.
  3. Everything is assembled into ONE multimodal chat message — a single
     text block followed by base64 image blocks — using LangChain's
     provider-agnostic content-block format, so the same message works
     with Claude, GPT and Gemini chat models.
"""

import base64
import io
from typing import Any

import fitz  # PyMuPDF
import pdfplumber

# Images smaller than this on either side are almost always logos, icons or
# decorative rules — not figures worth sending to the LLM.
MIN_IMAGE_DIMENSION = 100

# Providers cap how many images one request may carry (OpenAI ~20 is the
# lowest common denominator across the supported models).
MAX_IMAGES = 20


def _table_to_markdown(table: list[list[str | None]]) -> str:
    """Render one pdfplumber table (list of rows) as a markdown table."""
    if not table:
        return ""

    def fmt_row(row: list[str | None]) -> str:
        cells = [(cell or "").replace("\n", " ").strip() for cell in row]
        return "| " + " | ".join(cells) + " |"

    header, *body = table
    lines = [fmt_row(header), "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend(fmt_row(row) for row in body)
    return "\n".join(lines)


def extract_text_and_tables(pdf_bytes: bytes) -> str:
    """Extract page text (PyMuPDF) and tables as markdown (pdfplumber).

    Body prose comes from PyMuPDF, which reconstructs word spacing far more
    reliably than pdfplumber on tightly-kerned / LaTeX-typeset papers (where
    pdfplumber's gap-threshold heuristic runs words together). Tables still
    come from pdfplumber, which detects and structures them better. Both
    libraries iterate the same page order, so tables are appended after the
    page's prose to stay near their surrounding context.
    """
    sections: list[str] = []
    with (
        fitz.open(stream=pdf_bytes, filetype="pdf") as doc,
        pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf,
    ):
        for number, (fitz_page, plumber_page) in enumerate(
            zip(doc, pdf.pages), start=1
        ):
            parts = [f"## Page {number}"]
            text = fitz_page.get_text("text").strip()
            if text:
                parts.append(text)

            for index, table in enumerate(plumber_page.extract_tables(), start=1):
                markdown = _table_to_markdown(table)
                if markdown:
                    parts.append(f"### Table {number}.{index}\n{markdown}")

            if len(parts) > 1:
                sections.append("\n\n".join(parts))
    return "\n\n".join(sections)


def extract_images(
    pdf_bytes: bytes, max_images: int = MAX_IMAGES
) -> list[dict[str, str]]:
    """Extract embedded images with PyMuPDF.

    Returns a list of {"data": <base64>, "mime_type": ...}, deduplicated by
    xref and filtered to skip icon-sized images.
    """
    images: list[dict[str, str]] = []
    seen_xrefs: set[int] = set()

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for page in doc:
            for image_info in page.get_images(full=True):
                xref = image_info[0]
                if xref in seen_xrefs:
                    continue
                seen_xrefs.add(xref)

                extracted = doc.extract_image(xref)
                if (
                    extracted["width"] < MIN_IMAGE_DIMENSION
                    or extracted["height"] < MIN_IMAGE_DIMENSION
                ):
                    continue

                images.append(
                    {
                        "data": base64.b64encode(extracted["image"]).decode("ascii"),
                        "mime_type": f"image/{extracted['ext']}",
                    }
                )
                if len(images) >= max_images:
                    return images
    return images


def build_multimodal_message(
    pdf_bytes: bytes,
    instruction: str = "Summarize this scientific paper.",
    include_images: bool = True,
) -> dict[str, Any]:
    """Assemble ONE multimodal chat message from a PDF.

    Content layout: a single text block (instruction + extracted text and
    tables) followed by one image block per embedded figure. The blocks use
    LangChain's standard content format, accepted by HumanMessage across
    Claude, GPT and Gemini chat models.

    Set include_images=False for text-only models (e.g. Llama 3.3, Gemma):
    the figures are dropped and only the text/tables block is sent.
    """
    text = extract_text_and_tables(pdf_bytes)
    figures_note = (
        "The paper's text and tables follow, then its figures as images.\n\n"
        if include_images
        else "The paper's text and tables follow.\n\n"
    )
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": f"{instruction}\n\n{figures_note}{text}",
        }
    ]

    if include_images:
        for image in extract_images(pdf_bytes):
            content.append(
                {
                    "type": "image",
                    "source_type": "base64",
                    "data": image["data"],
                    "mime_type": image["mime_type"],
                }
            )

    return {"role": "user", "content": content}
