"""Ingestion: PDF bytes -> pages -> chunks -> embeddings -> store."""

from __future__ import annotations

import hashlib

from pydantic import BaseModel

from docagent.config import Settings
from docagent.embeddings import Embedder
from docagent.ingest.chunking import chunk_text
from docagent.ingest.pdf import extract_pages
from docagent.models import Chunk, Document
from docagent.store.base import DocumentStore


class IngestResult(BaseModel):
    document: Document
    num_chunks: int
    already_ingested: bool = False
    warnings: list[str] = []


def ingest_pdf(
    data: bytes, filename: str, *, store: DocumentStore, embedder: Embedder, settings: Settings
) -> IngestResult:
    sha256 = hashlib.sha256(data).hexdigest()
    # Idempotent: the same bytes uploaded twice map to the same document.
    if existing := store.find_by_sha256(sha256):
        return IngestResult(document=existing, num_chunks=0, already_ingested=True)

    pages, warnings = extract_pages(
        data,
        ocr_enabled=settings.ocr_enabled,
        ocr_min_chars=settings.ocr_min_chars,
        ocr_dpi=settings.ocr_dpi,
        ocr_max_pages=settings.ocr_max_pages,
    )
    doc = Document(
        id=sha256[:16],  # content-addressed id: stable across re-ingests and environments
        filename=filename,
        sha256=sha256,
        num_pages=len(pages),
        ocr_pages=[p.page_no for p in pages if p.ocr],
    )
    chunks: list[Chunk] = []
    for page in pages:
        for i, text in enumerate(chunk_text(page.text, settings.chunk_size, settings.chunk_overlap)):
            chunks.append(
                Chunk(
                    id=f"{doc.id}:p{page.page_no}:c{i}",
                    doc_id=doc.id,
                    filename=filename,
                    page_no=page.page_no,
                    chunk_index=i,
                    text=text,
                )
            )
    if not chunks:
        warnings.append("no text could be extracted from this document")
    embeddings = embedder.embed_documents([c.text for c in chunks]) if chunks else []
    store.add_document(doc, pages, chunks, embeddings)
    return IngestResult(document=doc, num_chunks=len(chunks), warnings=warnings)
