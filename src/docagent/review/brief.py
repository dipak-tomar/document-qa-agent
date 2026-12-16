"""Document brief: a small, separate agent built with Strands Agents.

What it does: given one ingested document, an agent reads it page by page through two tools
and returns a `DocumentBrief` (summary, key facts with page numbers, open questions), validated
by Pydantic via Strands' structured output.

Why this part uses Strands and not LangGraph: the Q&A path needs explicit control (a mandatory
retrieval step, a bounded loop, a deterministic grounding check), which is what a LangGraph
state machine is for. The brief is the opposite case: an open-ended "read what you need, then
summarise" loop where letting the model drive is fine. Strands is built around exactly that
model-driven loop - an Agent is a model + tools + prompt - with very little code.
Why Strands rather than CrewAI: one agent with two tools does not need CrewAI's crew/role/task
abstractions, Strands has a much smaller dependency tree, and it has first-class Amazon Bedrock
support, which matches the AWS deployment target.

This module only depends on the DocumentStore interface, not on the LangGraph code.
"""

from __future__ import annotations

from pydantic import BaseModel, Field
from strands import Agent, tool
from strands.hooks import BeforeModelCallEvent
from strands.models import Model

from docagent.config import Settings
from docagent.llm import DEFAULT_MODELS
from docagent.store.base import DocumentStore

MAX_PAGE_CHARS = 4000
MAX_MODEL_CALLS = 12  # hard cap on the model-driven loop; bounds cost and tokens per request


class KeyFact(BaseModel):
    fact: str
    page: int = Field(ge=1, description="Page the fact appears on.")


class DocumentBrief(BaseModel):
    title: str = Field(description="What the document is, in a few words.")
    summary: str = Field(description="Three sentences at most.")
    key_facts: list[KeyFact] = Field(description="The most important concrete facts, each with its page.")
    open_questions: list[str] = Field(
        default_factory=list, description="Things a reader would want to know that the document does not say."
    )


SYSTEM_PROMPT = """You write short, factual briefs of documents.
First call get_outline, then read the pages you need with read_page.
Only state facts that appear in the pages you read, and give the page number for each."""


class BriefNotAvailable(RuntimeError):
    pass


class BriefFailed(RuntimeError):
    pass


def build_strands_model(settings: Settings) -> Model:
    """Map our provider setting onto a Strands model provider."""
    provider = settings.llm_provider
    model_id = settings.llm_model or DEFAULT_MODELS.get(provider, "")
    if provider == "ollama":
        from strands.models.ollama import OllamaModel

        return OllamaModel(settings.ollama_base_url, model_id=model_id, temperature=settings.llm_temperature)
    if provider == "openai":
        from strands.models.openai import OpenAIModel

        return OpenAIModel(model_id=model_id, params={"temperature": settings.llm_temperature})
    if provider == "openrouter":
        from strands.models.openai import OpenAIModel

        if settings.openrouter_api_key is None:
            raise BriefNotAvailable("DOCAGENT_LLM_PROVIDER=openrouter needs OPENROUTER_API_KEY")
        return OpenAIModel(
            client_args={
                "api_key": settings.openrouter_api_key.get_secret_value(),
                "base_url": settings.openrouter_base_url,
            },
            model_id=model_id,
            params={"temperature": settings.llm_temperature},
        )
    if provider == "anthropic":
        from strands.models.anthropic import AnthropicModel

        return AnthropicModel(model_id=model_id, max_tokens=2048)
    raise BriefNotAvailable(
        "the document brief needs an LLM; set DOCAGENT_LLM_PROVIDER to "
        "ollama, openrouter, openai or anthropic"
    )


def make_tools(store: DocumentStore, doc_id: str) -> list:
    """Tools are closures over one document, so the agent cannot wander into other documents."""

    @tool
    def get_outline() -> str:
        """List the document's pages with the first line of each page."""
        doc = store.get_document(doc_id)
        lines = [f"{doc.filename}: {doc.num_pages} pages"]
        for page in store.get_pages(doc_id):
            first = next((ln for ln in page.text.splitlines() if ln.strip()), "(empty page)")
            lines.append(f"page {page.page_no}: {first[:100]}")
        return "\n".join(lines)

    @tool
    def read_page(page: int) -> str:
        """Return the full text of one page (1-based page number).

        Args:
            page: 1-based page number.
        """
        pages = {p.page_no: p.text for p in store.get_pages(doc_id)}
        if page not in pages:
            return f"Error: page {page} does not exist; valid pages are 1-{len(pages)}."
        return pages[page][:MAX_PAGE_CHARS]

    return [get_outline, read_page]


def write_brief(store: DocumentStore, doc_id: str, model: Model) -> DocumentBrief:
    agent = Agent(
        model=model,
        tools=make_tools(store, doc_id),
        system_prompt=SYSTEM_PROMPT,
        callback_handler=None,  # no streaming to stdout from inside an API server
    )

    # The loop is model-driven, so put a hard ceiling on it: a model that keeps calling tools
    # is cancelled at the next safe point instead of running (and billing) indefinitely.
    model_calls = 0

    def limit_model_calls(event: BeforeModelCallEvent) -> None:
        nonlocal model_calls
        model_calls += 1
        if model_calls > MAX_MODEL_CALLS:
            event.agent.cancel(message="model call budget exhausted")

    agent.add_hook(limit_model_calls)
    result = agent("Write a brief of this document.", structured_output_model=DocumentBrief)
    brief: DocumentBrief | None = getattr(result, "structured_output", None)
    if brief is None:
        raise BriefFailed(f"agent stopped without a brief (stop reason: {result.stop_reason})")
    # Same idea as the Q&A grounding check: page numbers are validated against the real document.
    num_pages = store.get_document(doc_id).num_pages
    brief.key_facts = [f for f in brief.key_facts if f.page <= num_pages]
    return brief
