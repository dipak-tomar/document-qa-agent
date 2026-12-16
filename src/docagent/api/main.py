"""REST API.

  GET  /health                          liveness + which providers are configured (no auth)
  POST /documents                       upload a PDF (multipart), returns the ingest result
  GET  /documents                       list ingested documents
  POST /ask                             question -> answer with page citations (LangGraph agent)
  POST /documents/{doc_id}/invoice      structured invoice extraction
  POST /documents/{doc_id}/brief        document brief (Strands agent; needs an LLM provider)

All other endpoints require `X-API-Key` when DOCAGENT_API_KEY is set.
Run: uv run uvicorn docagent.api.main:app --reload
"""

from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from docagent.config import get_settings
from docagent.extraction.invoice import (
    InvoiceExtraction,
    LLMInvoiceExtractor,
    RuleInvoiceExtractor,
    extract_invoice,
)
from docagent.ingest.pipeline import IngestResult
from docagent.llm import OfflineChatModel
from docagent.models import Answer, Document
from docagent.review.brief import (
    BriefFailed,
    BriefNotAvailable,
    DocumentBrief,
    build_strands_model,
    write_brief,
)
from docagent.service import DocAgentService, DocumentNotFound

log = logging.getLogger("docagent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the service once per process (loads the embedding model, connects to the store).
    # Tests replace app.state.service with one wired to in-memory fakes.
    if not hasattr(app.state, "service"):
        app.state.service = DocAgentService(get_settings())
    yield


app = FastAPI(title="Document Agent", version="0.1.0", lifespan=lifespan)


def get_service(request: Request) -> DocAgentService:
    return request.app.state.service


Service = Annotated[DocAgentService, Depends(get_service)]


def require_api_key(svc: Service, x_api_key: Annotated[str | None, Header()] = None) -> None:
    """Simple shared-secret auth, enabled by setting DOCAGENT_API_KEY. It authenticates the
    caller but does not separate tenants: every caller with the key sees every document."""
    expected = svc.settings.api_key
    if expected is None:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected.get_secret_value()):
        raise HTTPException(401, "missing or invalid X-API-Key header")


router = APIRouter(dependencies=[Depends(require_api_key)])


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    doc_ids: list[str] | None = Field(None, description="Restrict the search to these documents.")


class HealthResponse(BaseModel):
    status: str
    llm_provider: str
    embedding: str
    store: str
    documents: int


@app.get("/health", response_model=HealthResponse)
def health(svc: Service) -> HealthResponse:
    return HealthResponse(
        status="ok",
        llm_provider=svc.settings.llm_provider,
        embedding=svc.embedder.name,
        store=svc.settings.store,
        documents=len(svc.list_documents()),
    )


@router.post("/documents", response_model=IngestResult, status_code=201)
async def upload_document(file: UploadFile, svc: Service) -> IngestResult:
    limit = svc.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file larger than {svc.settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "only PDF files are supported")
    try:
        # OCR and embedding are CPU-bound and blocking; keep them off the event loop.
        return await run_in_threadpool(svc.ingest, data, file.filename or "upload.pdf")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/documents", response_model=list[Document])
def list_documents(svc: Service) -> list[Document]:
    return svc.list_documents()


@router.post("/ask", response_model=Answer)
def ask(body: AskRequest, svc: Service) -> Answer:
    # Plain `def` endpoints run in FastAPI's threadpool, so the blocking LLM call is fine here.
    try:
        return svc.ask(body.question, body.doc_ids)
    except DocumentNotFound as exc:
        raise HTTPException(404, f"unknown document {exc.args[0]}") from exc


@router.post("/documents/{doc_id}/invoice", response_model=InvoiceExtraction)
def extract_invoice_fields(doc_id: str, svc: Service) -> InvoiceExtraction:
    try:
        text = svc.document_text(doc_id)
    except DocumentNotFound as exc:
        raise HTTPException(404, f"unknown document {doc_id}") from exc
    extractor = (
        RuleInvoiceExtractor() if isinstance(svc.model, OfflineChatModel) else LLMInvoiceExtractor(svc.model)
    )
    try:
        return extract_invoice(text, extractor)
    except ValueError as exc:  # includes pydantic.ValidationError from malformed model output
        raise HTTPException(502, f"extraction produced invalid output: {exc}") from exc


@router.post("/documents/{doc_id}/brief", response_model=DocumentBrief)
def document_brief(doc_id: str, svc: Service) -> DocumentBrief:
    try:
        svc.get_document(doc_id)
        model = build_strands_model(svc.settings)
    except DocumentNotFound as exc:
        raise HTTPException(404, f"unknown document {doc_id}") from exc
    except BriefNotAvailable as exc:
        raise HTTPException(503, str(exc)) from exc
    try:
        return write_brief(svc.store, doc_id, model)
    except BriefFailed as exc:
        raise HTTPException(502, str(exc)) from exc


app.include_router(router)
