"""Tools the agent can call, plus the `Evidence` bookkeeping that makes citations trustworthy.

Every piece of text a tool shows the model is registered as an Evidence item with a short id
("S1", "S2", ...). The model cites those ids; the server maps them back to document + page.
So the model never writes a page number itself and cannot invent one.
"""

from __future__ import annotations

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from docagent.retrieval.retriever import RetrievalOptions, Retriever

MAX_PAGE_CHARS = 4000  # keep a single read_page result from flooding the context window


class Evidence(BaseModel):
    sid: str  # short id shown to the model, e.g. "S3"
    key: str  # stable identity for de-duplication: chunk id or "doc:page"
    doc_id: str
    filename: str
    page: int
    text: str


# --- Tool argument schemas (these become the JSON schemas the LLM sees) ---------------------


class SearchDocumentsArgs(BaseModel):
    """Search the ingested documents. Returns the most relevant passages."""

    query: str = Field(description="What to look for. Rephrase the question with likely document wording.")


class ReadPageArgs(BaseModel):
    """Read the full text of one page, e.g. to see the context around a search result."""

    filename: str = Field(description="Exact filename as shown in search results.")
    page: int = Field(description="1-based page number.", ge=1)


TOOL_SCHEMAS = {"search_documents": SearchDocumentsArgs, "read_page": ReadPageArgs}


def tool_specs() -> list[dict]:
    """Tool definitions to bind to the chat model.

    Built explicitly so the tool *name* the model sees is the key above. Binding the Pydantic
    classes directly would name the tools after the classes ("SearchDocumentsArgs"), and the
    model's calls would then not match our dispatcher. (The eval caught exactly that bug.)
    """
    specs = []
    for name, schema in TOOL_SCHEMAS.items():
        spec = convert_to_openai_tool(schema)
        spec["function"]["name"] = name
        specs.append(spec)
    return specs


class Toolbox:
    """Executes tool calls against the retriever and store, and assigns evidence ids.

    Every search uses the same retrieval options (mode, filters, reranking) as the request.
    Query rewriting, if enabled, applies only to the first search with the user's question;
    the agent's own searches are already reworded by the model.
    """

    def __init__(self, retriever: Retriever, options: RetrievalOptions):
        self.retriever = retriever
        self.store = retriever.store
        self.options = options
        self.filters = options.filters
        self.rewritten: list[str] = []  # rewritten queries, for the tool log

    def initial_search(self, question: str) -> tuple[str, list[Evidence]]:
        result = self.retriever.retrieve(question, self.options)
        self.rewritten = result.queries[1:]
        return self._format_hits(result.hits, {})

    def run(self, name: str, args: dict, known: dict[str, Evidence]) -> tuple[str, list[Evidence]]:
        """Run one tool. Returns (text for the model, newly created evidence)."""
        if name not in TOOL_SCHEMAS:
            return f"Error: unknown tool {name!r}. Available: {', '.join(TOOL_SCHEMAS)}", []
        try:
            parsed = TOOL_SCHEMAS[name].model_validate(args)  # schema-validate model-written arguments
        except ValueError as exc:
            return f"Error: invalid arguments for {name}: {exc}", []
        if name == "search_documents":
            return self.search(parsed.query, known)
        return self.read_page(parsed.filename, parsed.page, known)

    def search(self, query: str, known: dict[str, Evidence]) -> tuple[str, list[Evidence]]:
        options = self.options.model_copy(update={"rewrite": False})
        return self._format_hits(self.retriever.retrieve(query, options).hits, known)

    def _format_hits(self, hits, known: dict[str, Evidence]) -> tuple[str, list[Evidence]]:
        if not hits:
            return "No matching passages found.", []
        items = [(h.chunk.id, h.chunk.doc_id, h.chunk.filename, h.chunk.page_no, h.chunk.text) for h in hits]
        return self._register(items, known)

    def read_page(self, filename: str, page: int, known: dict[str, Evidence]) -> tuple[str, list[Evidence]]:
        docs = [d for d in self.store.list_documents() if d.filename == filename]
        if self.filters is not None:  # the agent may only read documents the request allows
            docs = [d for d in docs if self.filters.matches(d)]
        if not docs:
            return f"Error: no document named {filename!r}.", []
        doc = docs[0]
        pages = {p.page_no: p for p in self.store.get_pages(doc.id)}
        if page not in pages:
            return f"Error: {filename} has pages 1-{doc.num_pages}, not {page}.", []
        text = pages[page].text[:MAX_PAGE_CHARS]
        return self._register([(f"{doc.id}:page:{page}", doc.id, filename, page, text)], known)

    def _register(self, items, known: dict[str, Evidence]) -> tuple[str, list[Evidence]]:
        by_key = {e.key: e for e in known.values()}
        new: list[Evidence] = []
        lines: list[str] = []
        for key, doc_id, filename, page, text in items:
            ev = by_key.get(key)
            if ev is None:
                ev = Evidence(
                    sid=f"S{len(known) + len(new) + 1}",
                    key=key,
                    doc_id=doc_id,
                    filename=filename,
                    page=page,
                    text=text,
                )
                new.append(ev)
            lines.append(format_evidence(ev))
        return "\n\n".join(lines), new


def format_evidence(ev: Evidence) -> str:
    return f"[{ev.sid}] ({ev.filename}, page {ev.page})\n{ev.text}"
