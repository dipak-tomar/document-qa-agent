"""Rerankers: reorder retrieved candidates with a more careful look at query and passage.

    LexicalReranker  local and deterministic, no model and no key. Scores each candidate by how
                     much of the query it covers, weighting rare terms higher, plus matched
                     word pairs and a small prior for the retriever's own order.
    LLMReranker      asks the configured chat model (for example gpt-4o-mini via OpenRouter)
                     to order the passages. Off by default; costs one LLM call per search.

Why a lexical reranker rather than a cross-encoder: a cross-encoder (for example a MiniLM
model run with ONNX) is the stronger reranker, but it adds a model download, image size and
CPU time per candidate. The lexical one needs nothing, runs in well under a millisecond per
candidate, and is fully reproducible. Its known weakness is paraphrase: it cannot tell that
"vacation" means "annual leave". Its weights below were set by hand once, not tuned on the
golden set.
"""

from __future__ import annotations

import logging
import math
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from docagent.models import SearchHit
from docagent.retrieval.text import terms

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]: ...


class LexicalReranker:
    name = "lexical"

    def __init__(self, coverage_weight: float = 0.7, pair_weight: float = 0.2, prior_weight: float = 0.1):
        self.coverage_weight = coverage_weight
        self.pair_weight = pair_weight
        self.prior_weight = prior_weight

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits:
            return []
        q_terms = list(dict.fromkeys(terms(query)))
        q_pairs = set(zip(q_terms, q_terms[1:], strict=False))
        docs = [terms(h.chunk.text) for h in hits]
        doc_sets = [set(d) for d in docs]
        n = len(hits)
        # IDF over the candidate set: a term every candidate contains does not discriminate
        df = {t: sum(t in d for d in doc_sets) for t in q_terms}
        idf = {t: math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in q_terms}
        total_idf = sum(idf.values()) or 1.0

        scored = []
        for position, (hit, doc, doc_set) in enumerate(zip(hits, docs, doc_sets, strict=True)):
            coverage = sum(idf[t] for t in q_terms if t in doc_set) / total_idf
            doc_pairs = set(zip(doc, doc[1:], strict=False))
            pairs = len(q_pairs & doc_pairs) / len(q_pairs) if q_pairs else 0.0
            prior = 1.0 - position / n  # 1.0 for the retriever's first hit, falling linearly
            score = self.coverage_weight * coverage + self.pair_weight * pairs + self.prior_weight * prior
            scored.append((score, position, hit))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [SearchHit(chunk=hit.chunk, score=round(score, 6)) for score, _, hit in scored]


class PassageRanking(BaseModel):
    """The model's ordering of the passages."""

    ranking: list[str] = Field(
        description="Passage ids (e.g. 'P3'), most relevant to the question first. "
        "Include only passages that help answer it."
    )


RERANK_PROMPT = """You rank passages by how well they help answer a question.
Return passage ids, most useful first. Leave out passages that do not help at all.
Judge only by the passage text; do not answer the question."""

PASSAGE_CHARS = 700


class LLMReranker:
    """Order candidates with a chat model. Candidates the model leaves out keep their retrieval
    order after the ones it ranked (so a terse model cannot lose recall); ids it invents are
    ignored. If the call fails, the original order is returned and a warning is logged."""

    name = "llm"

    def __init__(self, model: BaseChatModel):
        self._structured = model.with_structured_output(PassageRanking)

    def rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if len(hits) < 2:
            return hits
        ids = {f"P{i}": hit for i, hit in enumerate(hits, start=1)}
        passages = "\n\n".join(f"[{pid}] {hit.chunk.text[:PASSAGE_CHARS]}" for pid, hit in ids.items())
        prompt = f"Question: {query}\n\nPassages:\n{passages}"
        try:
            result = self._structured.invoke([SystemMessage(RERANK_PROMPT), HumanMessage(prompt)])
            if not isinstance(result, PassageRanking):  # a dict from some providers; None if no tool call
                result = PassageRanking.model_validate(result)
        except Exception:  # provider error or unparsable output: keep the retrieval order
            log.warning("LLM rerank failed; keeping retrieval order", exc_info=True)
            return hits
        chosen = [pid.strip().upper() for pid in result.ranking]
        order = [pid for pid in dict.fromkeys(chosen) if pid in ids]
        order += [pid for pid in ids if pid not in order]
        n = len(order)
        return [SearchHit(chunk=ids[pid].chunk, score=(n - i) / n) for i, pid in enumerate(order)]
