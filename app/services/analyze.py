"""The brain: turn a PDF into structured metadata + a beginner-friendly digest.

One LLM call does the whole job. The PDF is reduced to text/tables, wrapped
with a system prompt that pins down the persona and an exact JSON shape, and
sent through the fallback-aware OpenRouter client. The model's reply is
parsed (tolerating markdown fences and surrounding prose) and split into the
two documents the rest of the app already knows about: PaperMetadata and
PaperAnalysis.

Free models are not reliable tool-callers, so we ask for JSON in the prompt
and parse it ourselves rather than depending on function-calling support.
"""

import json
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage

from app.models import KeywordDefinition, PaperAnalysis, PaperMetadata
from app.services import llm
from app.services.pdf_extract import build_multimodal_message

logger = logging.getLogger(__name__)


class AnalysisError(RuntimeError):
    """The LLM responded but its output could not be parsed into our schema."""


# The persona/rules come straight from the project spec (CLAUDE.md). The model
# must answer with ONE JSON object and nothing else; the keys map 1:1 onto
# PaperMetadata + PaperAnalysis.
SYSTEM_PROMPT = """\
You are a scientific-paper explainer. You read a research paper and produce a \
digest that a curious 15-year-old could enjoy, while staying factually exact.

Hard rules:
- Reply with EXACTLY ONE JSON object and nothing else — no markdown, no prose \
before or after, no code fences.
- Never invent numbers, names, or results. If something is not stated in the \
paper, use null (for strings) or an empty list.
- "story" must be genuinely simple: explain it like you're telling a friend \
over coffee — what problem bugged the researchers, why anyone should care, no \
jargon.
- "summary" is the opposite: dense and precise for someone in the field — \
methods, datasets, metrics, and results with the actual numbers from the paper.
- Reference specific figures/tables when relevant (e.g. "Figure 3 shows ...").

Output JSON with these exact keys:
{
  "title": string|null,
  "authors": [string],
  "abstract": string|null,
  "venue": string|null,
  "published": string|null,
  "doi": string|null,
  "keywords": [string],
  "story": string,
  "summary": string,
  "contributions": [string],
  "future_work": [string],
  "keyword_definitions": [{"term": string, "definition": string}],
  "data_availability": string|null,
  "code_availability": string|null
}

Field guidance:
- contributions: the core things they did (2-5 points).
- future_work: limitations they admit + what comes next.
- keyword_definitions: 3-8 key technical terms, each with a plain-English \
definition.
- data_availability / code_availability: quote or paraphrase any statement \
about where the data/code can be found, else null."""

INSTRUCTION = (
    "Analyze the following scientific paper and return the JSON object "
    "described in the system message."
)

# Trailing commas before a closing brace/bracket are the most common reason
# otherwise-valid model JSON fails to parse; strip them as a repair pass.
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")

# The schema keys we expect on the real object. Models sometimes emit stray
# little objects (a lone "{...}" in prose, a leaked equation) alongside the
# answer; scoring by how many of these keys a candidate carries lets us pick
# the actual result rather than the first brace we stumble on.
_SCHEMA_KEYS = frozenset(
    {
        "title",
        "authors",
        "abstract",
        "venue",
        "published",
        "doi",
        "keywords",
        "story",
        "summary",
        "contributions",
        "future_work",
        "keyword_definitions",
        "data_availability",
        "code_availability",
    }
)


def _best_object(text: str) -> dict[str, Any] | None:
    """Return the best schema-matching JSON object embedded anywhere in text.

    Scans every '{' and asks json's decoder to read one complete value from
    there, so a real object survives leading junk (stray '{', echoed paper
    text) and trailing junk (a spurious '}') — raw_decode stops at the object's
    own closing brace. The candidate matching the most schema keys wins.
    """
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    best_score = 0
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        score = len(_SCHEMA_KEYS & parsed.keys())
        if score > best_score:
            best, best_score = parsed, score
    return best


def _extract_json(text: str) -> dict[str, Any]:
    """Pull the JSON object out of a model reply that may wrap it in junk."""
    # Try the raw text first, then a trailing-comma-repaired copy — the repair
    # fixes the single most common reason a real object won't parse.
    for candidate in (text, _TRAILING_COMMA_RE.sub(r"\1", text)):
        found = _best_object(candidate)
        if found is not None:
            return found

    # Surface what the model actually said so the failure is diagnosable.
    preview = text[:2000].replace("\n", "\\n")
    logger.warning("Unparseable LLM reply (%d chars): %s", len(text), preview)
    raise AnalysisError("Model reply did not contain a parseable JSON object")


def _message_text(response: AIMessage) -> str:
    """Flatten an AIMessage's content to a string (it may be a block list)."""
    content = response.content
    if isinstance(content, str):
        return content
    parts = [
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "".join(parts)


def _split_result(data: dict[str, Any], model_name: str) -> tuple[
    PaperMetadata, PaperAnalysis
]:
    """Map the flat LLM JSON onto our two persisted models."""
    metadata = PaperMetadata(
        title=data.get("title"),
        authors=data.get("authors") or [],
        abstract=data.get("abstract"),
        venue=data.get("venue"),
        published=data.get("published"),
        doi=data.get("doi"),
        keywords=data.get("keywords") or [],
    )
    definitions = [
        KeywordDefinition(term=item["term"], definition=item["definition"])
        for item in (data.get("keyword_definitions") or [])
        if isinstance(item, dict) and item.get("term") and item.get("definition")
    ]
    analysis = PaperAnalysis(
        story=data.get("story"),
        summary=data.get("summary"),
        contributions=data.get("contributions") or [],
        future_work=data.get("future_work") or [],
        keyword_definitions=definitions,
        data_availability=data.get("data_availability"),
        code_availability=data.get("code_availability"),
        model=model_name,
    )
    return metadata, analysis


def analyze_paper(pdf_bytes: bytes) -> tuple[PaperMetadata, PaperAnalysis]:
    """Run the full LLM analysis for one PDF.

    Returns (metadata, analysis). Raises AnalysisError if the model's reply
    cannot be parsed, or propagates the OpenRouter error if both the primary
    and fallback models fail.
    """
    human = build_multimodal_message(
        pdf_bytes, instruction=INSTRUCTION, include_images=False
    )
    messages: list[Any] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        human,
    ]

    # Force JSON output where the provider supports it (Groq, OpenAI-compatible
    # all honor this); the prompt also instructs JSON, so models without native
    # support still get the instruction.
    response = llm.invoke_with_fallback(
        messages, response_format={"type": "json_object"}
    )
    metadata = response.response_metadata or {}
    model_name = metadata.get("model_name") or llm.PRIMARY_MODEL

    if metadata.get("finish_reason") == "length":
        logger.warning(
            "LLM reply hit the max_tokens limit and was truncated; JSON may be "
            "incomplete. Consider raising LLM_MAX_TOKENS."
        )

    raw = _message_text(response)
    logger.info("LLM returned %d chars; parsing JSON", len(raw))
    data = _extract_json(raw)
    return _split_result(data, model_name)
