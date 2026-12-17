"""Domain objects shared by ingestion, storage, the agent and the API."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field, model_validator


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
    # Optional metadata supplied at upload time (as a document management system would), used by
    # retrieval filters. Not extracted from the PDF.
    doc_type: str | None = None
    doc_date: date | None = None


class SearchFilters(BaseModel):
    """Metadata filters for retrieval. All given conditions must hold (AND).

    The pgvector store turns these into SQL WHERE clauses, so filtering happens inside the
    query rather than on the top-k results afterwards. A date bound excludes documents that
    have no `doc_date`.
    """

    doc_ids: list[str] | None = Field(None, description="Only these document ids.")
    doc_types: list[str] | None = Field(None, description="Only documents with one of these types.")
    date_from: date | None = Field(None, description="Only documents dated on or after this day.")
    date_to: date | None = Field(None, description="Only documents dated on or before this day.")

    @model_validator(mode="after")
    def _check_range(self) -> SearchFilters:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be after date_to")
        return self

    def is_empty(self) -> bool:
        return not (self.doc_ids or self.doc_types or self.date_from or self.date_to)

    def matches(self, doc: Document) -> bool:
        if self.doc_ids and doc.id not in self.doc_ids:
            return False
        if self.doc_types and doc.doc_type not in self.doc_types:
            return False
        if (self.date_from or self.date_to) and doc.doc_date is None:
            return False
        if self.date_from and doc.doc_date < self.date_from:
            return False
        return not (self.date_to and doc.doc_date > self.date_to)


class Chunk(BaseModel):
    id: str
    doc_id: str
    filename: str
    page_no: int
    chunk_index: int
    text: str


class SearchHit(BaseModel):
    chunk: Chunk
    # Higher is better. Its meaning depends on how the hit was produced: cosine similarity
    # (dense), ts_rank or BM25 (keyword), a reciprocal-rank-fusion score (hybrid), or a
    # reranker score. Compare scores only within one result list.
    score: float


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
