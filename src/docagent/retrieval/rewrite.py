"""Optional query rewriting: turn a conversational question into a search query.

Off by default (DOCAGENT_QUERY_REWRITE=false). When on, the chat model rewrites the user's
question once, before the first retrieval, into wording a document would likely use. The
retriever then searches with *both* the original and the rewritten query and fuses the
results, so a bad rewrite can add noise but cannot remove what the original query found.
"""

from __future__ import annotations

import logging
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 300


class QueryRewriter(Protocol):
    def rewrite(self, question: str) -> str | None: ...


class RewrittenQuery(BaseModel):
    query: str = Field(description="A short search query using the words a document would likely use.")


REWRITE_PROMPT = """Rewrite the user's question as a short search query for a document index.
- Use the vocabulary a policy, manual, specification or invoice would use.
- Keep names, ids, codes and numbers exactly as written.
- Do not answer the question and do not add facts."""


class LLMQueryRewriter:
    def __init__(self, model: BaseChatModel):
        self._structured = model.with_structured_output(RewrittenQuery)

    def rewrite(self, question: str) -> str | None:
        try:
            result = self._structured.invoke([SystemMessage(REWRITE_PROMPT), HumanMessage(question)])
            if not isinstance(result, RewrittenQuery):  # a dict from some providers; None if no tool call
                result = RewrittenQuery.model_validate(result)
        except Exception:
            log.warning("query rewrite failed; searching with the original question", exc_info=True)
            return None
        query = " ".join(result.query.split())[:MAX_QUERY_CHARS]
        if not query or query.lower() == question.strip().lower():
            return None
        return query
