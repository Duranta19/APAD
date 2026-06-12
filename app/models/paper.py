"""MongoDB document models.

Two collections:
  - papers: one document per Drive PDF, carrying its processing status and
    every artifact the LangChain pipeline produces.
  - digests: one document per digest email sent, for auditing/idempotency.

Documents are validated through these models on the way in and out of Mongo;
`_id` is exposed as `id` and coerced from ObjectId to str.
"""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

# Mongo returns _id as a bson.ObjectId; coerce to str for the API layer.
ObjectIdStr = Annotated[str, BeforeValidator(str)]


def utcnow() -> datetime:
    return datetime.now(UTC)


class ProcessingStatus(StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class PaperMetadata(BaseModel):
    """Bibliographic metadata extracted from the PDF."""

    title: str | None = None
    authors: list[str] = []
    abstract: str | None = None
    venue: str | None = None
    published: str | None = None
    doi: str | None = None
    keywords: list[str] = []


class KeywordDefinition(BaseModel):
    term: str
    definition: str


class PaperAnalysis(BaseModel):
    """Everything the LLM pipeline generates for one paper."""

    story: str | None = None
    summary: str | None = None
    contributions: list[str] = []
    future_work: list[str] = []
    keyword_definitions: list[KeywordDefinition] = []
    data_availability: str | None = None
    code_availability: str | None = None
    model: str | None = None  # which LLM produced this analysis


class MongoModel(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: ObjectIdStr | None = Field(default=None, alias="_id")

    def to_mongo(self) -> dict[str, Any]:
        """Serialize for insertion: drop the unset _id so Mongo assigns one."""
        doc = self.model_dump(by_alias=True)
        if doc.get("_id") is None:
            doc.pop("_id")
        return doc


class Paper(MongoModel):
    """A tracked Drive PDF and the results of processing it."""

    drive_file_id: str
    filename: str
    mime_type: str = "application/pdf"
    size: int | None = None
    web_view_link: str | None = None

    status: ProcessingStatus = ProcessingStatus.PENDING
    error: str | None = None

    paper_metadata: PaperMetadata | None = None
    analysis: PaperAnalysis | None = None

    email_sent: bool = False
    email_sent_at: datetime | None = None

    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    processed_at: datetime | None = None


class Digest(MongoModel):
    """Record of one digest email."""

    recipients: list[str]
    subject: str
    paper_ids: list[str] = []
    sent_at: datetime = Field(default_factory=utcnow)
