"""Turn (question, evidence) into a schema-validated AnswerDraft.

Two implementations with the same interface:
  LLMAnswerer        asks the chat model for structured output matching AnswerDraft.
  ExtractiveAnswerer no LLM: returns the single evidence sentence with the highest word overlap
                     with the question. A deliberately simple baseline that the eval compares
                     against, and what keyless tests/CI run.
"""

from __future__ import annotations

import re
from typing import Protocol

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, field_validator

from docagent.agent.tools import Evidence, format_evidence
from docagent.ingest.chunking import split_sentences


class AnswerDraft(BaseModel):
    """The only thing the LLM is allowed to produce for an answer."""

    answerable: bool = Field(description="false if the sources do not contain the answer")
    answer: str = Field(description="A concise answer, or a one-sentence note on what is missing.")
    # Required on purpose (no default): with an optional field, small models simply omit it,
    # and an uncited answer is useless to us. Required fields are enforced by JSON-schema
    # constrained decoding on providers that support it.
    source_ids: list[str] = Field(
        description="Ids of the sources that support the answer, e.g. ['S2']. Empty only if not answerable."
    )

    @field_validator("source_ids", mode="before")
    @classmethod
    def _normalise_ids(cls, value):
        # Small models sometimes write "[S2]" or "s2"; accept those, reject nothing here.
        if isinstance(value, str):
            value = re.split(r"[,\s]+", value)
        return [re.sub(r"[^A-Za-z0-9]", "", str(v)).upper() for v in value or [] if str(v).strip()]


class Answerer(Protocol):
    def answer(self, question: str, evidence: list[Evidence], feedback: str = "") -> AnswerDraft: ...


SYSTEM_PROMPT = """You answer questions using ONLY the numbered sources provided.
Rules:
- Cite every source you rely on by its id (for example "S2") in source_ids.
- If the sources do not contain the answer, set answerable to false and say what is missing.
- Be concise: one or two sentences. Quote numbers exactly as they appear in the sources.
- Never use outside knowledge."""


class LLMAnswerer:
    def __init__(self, model: BaseChatModel):
        self._structured = model.with_structured_output(AnswerDraft)

    def answer(self, question: str, evidence: list[Evidence], feedback: str = "") -> AnswerDraft:
        sources = "\n\n".join(format_evidence(e) for e in evidence) or "(no sources found)"
        prompt = f"Sources:\n{sources}\n\nQuestion: {question}"
        if feedback:
            prompt += f"\n\nYour previous answer was rejected: {feedback}"
        result = self._structured.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(prompt)])
        if isinstance(result, dict):  # some providers return a dict instead of the model
            result = AnswerDraft.model_validate(result)
        return result


_STOPWORDS = set(
    "a an the is are was were be been of to in on for by with at from as and or what which who whom "
    "how when where why does do did can could should would will shall may might must this that these "
    "those it its there their they them i we you your our my me any all per much many long".split()
)


def _terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:[.,][0-9]+)*", text.lower())
    # crude stemming: "days" -> "day", "receipts" -> "receipt"
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOPWORDS}


class ExtractiveAnswerer:
    def __init__(self, min_overlap: float = 0.34):
        self.min_overlap = min_overlap

    def answer(self, question: str, evidence: list[Evidence], feedback: str = "") -> AnswerDraft:
        q_terms = _terms(question)
        best: tuple[float, str, str] | None = None  # (score, sentence, sid)
        for ev in evidence:  # evidence is in retrieval order, so ties go to the better-ranked hit
            for sentence in split_sentences(ev.text):
                score = len(q_terms & _terms(sentence)) / max(len(q_terms), 1)
                if best is None or score > best[0]:
                    best = (score, sentence, ev.sid)
        if best is None or best[0] < self.min_overlap:
            return AnswerDraft(
                answerable=False, answer="The documents do not appear to answer this.", source_ids=[]
            )
        return AnswerDraft(answerable=True, answer=best[1], source_ids=[best[2]])
