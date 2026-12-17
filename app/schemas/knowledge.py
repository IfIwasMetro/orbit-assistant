import uuid
from datetime import datetime
from pydantic import BaseModel, Field


class DocumentIngestRequest(BaseModel):
    external_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=255)
    content: str = Field(..., min_length=1)
    category: str = Field(default="general", min_length=1, max_length=64)
    metadata_json: dict = Field(default_factory=dict)


class DocumentResponse(BaseModel):
    id: uuid.UUID
    external_id: str
    title: str
    category: str
    content_hash: str
    version: int
    metadata_json: dict
    created_at: datetime
    updated_at: datetime
    unchanged_skip: bool = False

    model_config = {"from_attributes": True}


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    category: str | None = None
    top_k: int = Field(default=4, ge=1, le=20)
    min_similarity: float = Field(default=0.25, ge=0.0, le=1.0)


class Citation(BaseModel):
    source_number: int
    document_id: uuid.UUID
    external_id: str
    document_title: str
    document_version: int
    chunk_id: uuid.UUID
    section_title: str | None
    char_start: int
    char_end: int
    similarity: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None = None
    citations: list[Citation]