"""Build and send the digest email for freshly-analyzed papers.

One execution gathers every COMPLETED paper not yet emailed (FIFO), renders a
beginner-friendly HTML digest, sends it over SMTP, records the Digest, and
flags those papers as emailed. The send happens before the papers are marked,
so a send failure leaves them unsent for the next run rather than silently
dropping them.

Recipients come from DIGEST_RECIPIENTS (comma-separated).
"""

import html
import logging
import os

from app.models import Digest, Paper
from app.services import email, papers

logger = logging.getLogger(__name__)

DIGEST_RECIPIENTS = os.getenv("DIGEST_RECIPIENTS", "")
DIGEST_SUBJECT_PREFIX = os.getenv("DIGEST_SUBJECT_PREFIX", "📄 A Paper A Day")


def _recipients() -> list[str]:
    recipients = [r.strip() for r in DIGEST_RECIPIENTS.split(",") if r.strip()]
    if recipients:
        return recipients
    # Default to mailing yourself (the SMTP sender).
    sender = os.getenv("MAIL_FROM", "") or os.getenv("MAIL_USERNAME", "")
    if sender:
        return [sender]
    raise RuntimeError(
        "DIGEST_RECIPIENTS is not set and no MAIL_FROM/MAIL_USERNAME to fall "
        "back on; add a comma-separated list of recipient emails to your .env."
    )


def _e(value: str | None) -> str:
    """HTML-escape, treating None as empty."""
    return html.escape(value or "")


def _render_paper(paper: Paper) -> str:
    """Render one paper as an HTML section."""
    meta = paper.paper_metadata
    analysis = paper.analysis
    title = _e(meta.title if meta else None) or _e(paper.filename)
    authors = ", ".join(meta.authors) if meta and meta.authors else ""

    parts = [f'<h2 style="margin-bottom:4px">{title}</h2>']
    if authors:
        parts.append(
            f'<p style="color:#666;margin-top:0"><em>{_e(authors)}</em></p>'
        )

    if analysis and analysis.story:
        parts.append("<h3>The Story</h3>")
        parts.append(f"<p>{_e(analysis.story)}</p>")

    if analysis and analysis.summary:
        parts.append("<h3>Technical Summary</h3>")
        parts.append(f"<p>{_e(analysis.summary)}</p>")

    if analysis and analysis.contributions:
        items = "".join(f"<li>{_e(c)}</li>" for c in analysis.contributions)
        parts.append(f"<h3>What they did</h3><ul>{items}</ul>")

    if analysis and analysis.future_work:
        items = "".join(f"<li>{_e(w)}</li>" for w in analysis.future_work)
        parts.append(f"<h3>Gaps &amp; Future Work</h3><ul>{items}</ul>")

    if analysis and analysis.keyword_definitions:
        defs = "".join(
            f"<li><strong>{_e(k.term)}:</strong> {_e(k.definition)}</li>"
            for k in analysis.keyword_definitions
        )
        parts.append(f"<h3>Key Terms</h3><ul>{defs}</ul>")

    availability = []
    if analysis and analysis.data_availability:
        availability.append(f"<strong>Data:</strong> {_e(analysis.data_availability)}")
    if analysis and analysis.code_availability:
        availability.append(f"<strong>Code:</strong> {_e(analysis.code_availability)}")
    if availability:
        parts.append("<p>" + "<br>".join(availability) + "</p>")

    if paper.web_view_link:
        parts.append(
            f'<p><a href="{_e(paper.web_view_link)}">Open the PDF in Drive →</a></p>'
        )

    return f'<section style="margin-bottom:40px">{"".join(parts)}</section>'


def build_digest_email(papers_to_send: list[Paper]) -> tuple[str, str]:
    """Return (subject, html_body) for a list of papers."""
    count = len(papers_to_send)
    noun = "paper" if count == 1 else "papers"
    if count == 1 and papers_to_send[0].paper_metadata:
        title = papers_to_send[0].paper_metadata.title
        subject = f"{DIGEST_SUBJECT_PREFIX}: {title}" if title else (
            f"{DIGEST_SUBJECT_PREFIX}: {count} new {noun}"
        )
    else:
        subject = f"{DIGEST_SUBJECT_PREFIX}: {count} new {noun}"

    sections = "".join(_render_paper(p) for p in papers_to_send)
    html_body = (
        '<div style="font-family:-apple-system,Segoe UI,Roboto,sans-serif;'
        'max-width:680px;margin:0 auto;color:#222;line-height:1.5">'
        f'<p>Here {"is" if count == 1 else "are"} {count} freshly-digested '
        f'{noun} for you.</p>{sections}'
        '<hr><p style="color:#999;font-size:12px">Sent by APAD — A Paper A Day.</p>'
        "</div>"
    )
    return subject, html_body


async def send_pending_digest() -> Digest | None:
    """Email every unsent COMPLETED paper as one digest.

    Returns the recorded Digest, or None if there was nothing to send.
    """
    pending = papers.list_unsent_completed()
    if not pending:
        logger.info("Digest: no unsent completed papers")
        return None

    recipients = _recipients()
    subject, html_body = build_digest_email(pending)

    logger.info("Digest: sending %d paper(s) to %s", len(pending), recipients)
    await email.send_message(recipients, subject, html_body)

    # Send succeeded — now record it and flag the papers.
    paper_ids = [p.id for p in pending if p.id]
    digest = papers.record_digest(recipients, subject, paper_ids)
    papers.mark_emailed([p.drive_file_id for p in pending])
    logger.info("Digest: sent and recorded as %s", digest.id)
    return digest
