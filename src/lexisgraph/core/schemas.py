from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, Field

SafeId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]+$", max_length=128)]
PageNumber = Annotated[int, Field(ge=1)]


class DocumentStatus(StrEnum):
    NEW = "new"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


class PageStatus(StrEnum):
    NEW = "new"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"


class Route(StrEnum):
    VISUAL = "visual"
    KEYWORD = "keyword"
    GRAPH = "graph"
    HYBRID = "hybrid"


class StepName(StrEnum):
    VISUAL = "visual"
    READING = "reading"
    TEXT = "text"
    GRAPH = "graph"


class StepStatus(StrEnum):
    PENDING = "pending"
    DONE = "done"
    FAILED = "failed"


class Document(BaseModel):
    document_id: SafeId
    tenant_id: SafeId
    filename: str = Field(min_length=1)
    file_path: str = Field(min_length=1)
    status: DocumentStatus = DocumentStatus.NEW
    page_count: int | None = Field(default=None, ge=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class Page(BaseModel):
    document_id: SafeId
    tenant_id: SafeId
    page_number: PageNumber
    image_path: str = Field(min_length=1)
    status: PageStatus = PageStatus.NEW
    error: str | None = None


class PageUnderstanding(BaseModel):
    text: str
    tables: list[str] = Field(default_factory=list)
    chart_summary: str | None = None
    has_signature: bool
    page_type: str = Field(min_length=1)


class Entity(BaseModel):
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)


class Relation(BaseModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    type: str = Field(min_length=1)


class SearchHit(BaseModel):
    document_id: SafeId
    page_number: PageNumber
    score: float = Field(allow_inf_nan=False)
    route: Route


class Citation(BaseModel):
    document_id: SafeId
    page_number: PageNumber


class Answer(BaseModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    route: Route | None = None
    reason: str | None = None