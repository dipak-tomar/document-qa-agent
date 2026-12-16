"""Application service: wires settings -> store, embedder, model, agent. The API, the CLI and
the eval harness all go through this one class, so they exercise exactly the same code."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from docagent.agent.answerers import Answerer, ExtractiveAnswerer, LLMAnswerer
from docagent.agent.graph import build_graph
from docagent.agent.tools import Toolbox
from docagent.config import Settings
from docagent.embeddings import Embedder, get_embedder
from docagent.ingest.pipeline import IngestResult, ingest_pdf
from docagent.llm import OfflineChatModel, get_chat_model
from docagent.models import Answer, Citation, Document
from docagent.store.base import DocumentStore
from docagent.store.memory import InMemoryStore

QUOTE_CHARS = 300


class DocumentNotFound(KeyError):
    pass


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

    # --- documents -------------------------------------------------------------------------
    def ingest(self, data: bytes, filename: str) -> IngestResult:
        return ingest_pdf(data, filename, store=self.store, embedder=self.embedder, settings=self.settings)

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

    # --- question answering ----------------------------------------------------------------
    def ask(self, question: str, doc_ids: list[str] | None = None) -> Answer:
        for doc_id in doc_ids or []:
            self.get_document(doc_id)
        toolbox = Toolbox(self.store, self.embedder, self.settings.top_k, doc_ids)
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
