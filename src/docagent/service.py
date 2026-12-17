"""Application service: wires settings -> store, embedder, model, agent. The API, the CLI and
the eval harness all go through this one class, so they exercise exactly the same code."""

from __future__ import annotations

from datetime import date

from langchain_core.language_models import BaseChatModel

from docagent.agent.answerers import Answerer, ExtractiveAnswerer, LLMAnswerer
from docagent.agent.graph import build_graph
from docagent.agent.tools import Toolbox
from docagent.config import Settings
from docagent.embeddings import Embedder, get_embedder
from docagent.ingest.pipeline import IngestResult, ingest_pdf
from docagent.llm import OfflineChatModel, get_chat_model
from docagent.models import Answer, Citation, Document, SearchFilters
from docagent.retrieval.rerank import LexicalReranker, LLMReranker, Reranker
from docagent.retrieval.retriever import RetrievalMode, RetrievalOptions, RetrievalResult, Retriever
from docagent.retrieval.rewrite import LLMQueryRewriter, QueryRewriter
from docagent.store.base import DocumentStore
from docagent.store.memory import InMemoryStore

QUOTE_CHARS = 300


class DocumentNotFound(KeyError):
    pass


class RetrievalUnavailable(ValueError):
    """A retrieval option was requested that this configuration cannot provide."""


def build_store(settings: Settings, embedder: Embedder) -> DocumentStore:
    if settings.store == "memory":
        return InMemoryStore()
    from docagent.store.pgvector import PgVectorStore

    return PgVectorStore(settings.database_url, embedder.name, embedder.dim)


class DocAgentService:
    def __init__(
        self,
        settings: Settings,
        *,
        store: DocumentStore | None = None,
        embedder: Embedder | None = None,
        model: BaseChatModel | None = None,
        answerer: Answerer | None = None,
    ):
        self.settings = settings
        self.embedder = embedder or get_embedder(settings)
        self.store = store or build_store(settings, self.embedder)
        self.model = model or get_chat_model(settings)
        # No LLM -> extractive baseline. Otherwise the LLM writes a structured answer.
        self.answerer = answerer or (
            ExtractiveAnswerer() if isinstance(self.model, OfflineChatModel) else LLMAnswerer(self.model)
        )
        # Rerankers and the rewriter that need a chat model exist only when there is one.
        has_llm = not isinstance(self.model, OfflineChatModel)
        self.rerankers: dict[str, Reranker] = {"lexical": LexicalReranker()}
        if has_llm:
            self.rerankers["llm"] = LLMReranker(self.model)
        self.rewriter: QueryRewriter | None = LLMQueryRewriter(self.model) if has_llm else None
        # Fail at start-up, not on the first request, if the configuration asks for an LLM step
        # without an LLM.
        self.retrieval_options(reranker=settings.reranker, rewrite_query=settings.query_rewrite)

    # --- documents -------------------------------------------------------------------------
    def ingest(
        self, data: bytes, filename: str, *, doc_type: str | None = None, doc_date: date | None = None
    ) -> IngestResult:
        return ingest_pdf(
            data,
            filename,
            store=self.store,
            embedder=self.embedder,
            settings=self.settings,
            doc_type=doc_type,
            doc_date=doc_date,
        )

    def list_documents(self) -> list[Document]:
        return self.store.list_documents()

    def get_document(self, doc_id: str) -> Document:
        doc = self.store.get_document(doc_id)
        if doc is None:
            raise DocumentNotFound(doc_id)
        return doc

    def document_text(self, doc_id: str) -> str:
        self.get_document(doc_id)
        return "\n\n".join(f"--- page {p.page_no} ---\n{p.text}" for p in self.store.get_pages(doc_id))

    # --- retrieval -------------------------------------------------------------------------
    def retrieval_options(
        self,
        *,
        doc_ids: list[str] | None = None,
        filters: SearchFilters | None = None,
        mode: RetrievalMode | None = None,
        reranker: str | None = None,
        rewrite_query: bool | None = None,
        top_k: int | None = None,
    ) -> RetrievalOptions:
        """Request options over configured defaults. `doc_ids` is merged into `filters`."""
        s = self.settings
        reranker = reranker or s.reranker
        if reranker != "none" and reranker not in self.rerankers:
            raise RetrievalUnavailable(f"reranker {reranker!r} needs an LLM provider (DOCAGENT_LLM_PROVIDER)")
        rewrite = s.query_rewrite if rewrite_query is None else rewrite_query
        if rewrite and self.rewriter is None:
            raise RetrievalUnavailable("query rewriting needs an LLM provider (DOCAGENT_LLM_PROVIDER)")
        if doc_ids:
            filters = (filters or SearchFilters()).model_copy(update={"doc_ids": doc_ids})
        for doc_id in (filters.doc_ids if filters else None) or []:
            self.get_document(doc_id)
        return RetrievalOptions(
            mode=mode or s.retrieval_mode,
            top_k=top_k or s.top_k,
            candidate_k=s.candidate_k,
            rrf_k=s.rrf_k,
            rerank=reranker != "none",
            rewrite=rewrite,
            filters=filters,
        )

    def retriever(self, reranker: str | None = None) -> Retriever:
        name = reranker or self.settings.reranker
        return Retriever(self.store, self.embedder, self.rerankers.get(name), self.rewriter)

    def search(self, query: str, *, reranker: str | None = None, **options) -> RetrievalResult:
        opts = self.retrieval_options(reranker=reranker, **options)
        return self.retriever(reranker).retrieve(query, opts)

    # --- question answering ----------------------------------------------------------------
    def ask(
        self,
        question: str,
        doc_ids: list[str] | None = None,
        *,
        filters: SearchFilters | None = None,
        mode: RetrievalMode | None = None,
        reranker: str | None = None,
        rewrite_query: bool | None = None,
    ) -> Answer:
        options = self.retrieval_options(
            doc_ids=doc_ids, filters=filters, mode=mode, reranker=reranker, rewrite_query=rewrite_query
        )
        toolbox = Toolbox(self.retriever(reranker), options)
        graph = build_graph(self.model, toolbox, self.answerer, self.settings.max_agent_steps)
        state = graph.invoke({"question": question}, {"recursion_limit": 25})

        draft, evidence = state["draft"], state.get("evidence", {})
        citations = [
            Citation(doc_id=ev.doc_id, filename=ev.filename, page=ev.page, quote=ev.text[:QUOTE_CHARS])
            for ev in (evidence[sid] for sid in draft.source_ids)
        ]
        return Answer(
            question=question,
            answer=draft.answer,
            answerable=draft.answerable,
            citations=citations,
            tool_calls=state.get("tool_log", []),
            warnings=state.get("warnings", []),
        )
