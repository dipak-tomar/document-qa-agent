"""Domain objects shared by ingestion, storage, the agent and the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Page(BaseModel):
    page_no: int  # 1-based, matches what a human sees in a PDF viewer
    text: str
    ocr: bool = False  # True when the text came from OCR rather than the PDF text layer


class Document(BaseModel):
    id: str
    filename: str
    sha256: str
    num_pages: int
    ocr_pages: list[int] = Field(default_factory=list)


class Chunk(BaseModel):
    id: str
    doc_id: str
    filename: str
    page_no: int
    chunk_index: int
    text: str


class SearchHit(BaseModel):
    chunk: Chunk
    score: float  # cosine similarity, higher is better


class Citation(BaseModel):
    doc_id: str
    filename: str
    page: int
    quote: str = Field(description="The evidence text the answer relies on (possibly truncated).")


class Answer(BaseModel):
    """What the API returns for a question. Built by the server, not directly by the LLM."""

    question: str
    answer: str
    answerable: bool
    citations: list[Citation]
    tool_calls: list[str] = Field(default_factory=list, description="Tools the agent called, in order.")
    warnings: list[str] = Field(default_factory=list)
