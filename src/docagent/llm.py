"""Chat-model factory. The rest of the code only sees a LangChain `BaseChatModel`, so switching
provider is a config change (DOCAGENT_LLM_PROVIDER), not a code change."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from docagent.config import Settings

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-5-5",
    "openrouter": "openai/gpt-4o-mini",
}


class OfflineChatModel(BaseChatModel):
    """A stand-in model for running without any LLM (tests, CI, keyless demos).

    It never calls tools and always says it is done, so the agent graph runs only its
    mandatory initial retrieval, and the answer is produced by the extractive answerer
    (see docagent.agent.answerers). It exists so that the whole pipeline - API, graph,
    citations, eval - is exercisable and measurable without a paid key.
    """

    @property
    def _llm_type(self) -> str:
        return "offline"

    def bind_tools(self, tools: Any, **kwargs: Any) -> OfflineChatModel:
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="DONE"))])


def get_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    model = settings.llm_model or DEFAULT_MODELS.get(provider, "")
    if provider == "offline":
        return OfflineChatModel()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model, base_url=settings.ollama_base_url, temperature=settings.llm_temperature
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=settings.llm_temperature, timeout=60, max_retries=2)
    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        if settings.openrouter_api_key is None:
            raise ValueError("DOCAGENT_LLM_PROVIDER=openrouter needs OPENROUTER_API_KEY")
        return ChatOpenAI(
            model=model,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            temperature=settings.llm_temperature,
            timeout=60,
            max_retries=2,
        )
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=settings.llm_temperature, timeout=60, max_retries=2)
    raise ValueError(f"unknown LLM provider {provider!r}")
