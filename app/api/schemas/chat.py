from __future__ import annotations

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    session_id: str | None = Field(default=None, min_length=8, max_length=128)


class SourceReference(BaseModel):
    document: str
    article: str | None = None
    subsection: str | None = None
    source_version: str | None = None
    evidence_id: str
    excerpt: str | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    request_id: str
    session_id: str
    trace: dict | None = None
