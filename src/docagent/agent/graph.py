"""The question-answering workflow as a LangGraph state machine.

    START -> retrieve -> agent --(tool calls?)--> tools --> agent ...
                           |
                           +--(done / step budget used)--> respond -> validate --(ok)--> END
                                                              ^           |
                                                              +--(retry)--+

  retrieve  always runs one search with the user's question (optionally also with a rewritten
            query, see docagent.retrieval). Recorded as if the model had called search_documents
            itself, so even a model that never calls tools gets evidence.
  agent     the chat model, with tools bound, decides whether it needs more: a reworded search
            or a full page read. Bounded by settings.max_agent_steps.
  tools     executes tool calls (arguments are schema-validated) and registers evidence ids.
  respond   produces an AnswerDraft (schema-validated structured output).
  validate  deterministic checks: cited ids must exist in the evidence; an "answerable" answer
            with no valid citation is sent back once with feedback, then refused.

Why a graph rather than one big prompt or a prebuilt ReAct agent: each step is a plain function
that can be unit-tested, the loop has an explicit budget, and the grounding check is code, not
a hope that the model follows instructions.
"""

from __future__ import annotations

import logging
import operator
from typing import Annotated, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError

from docagent.agent.answerers import AnswerDraft, Answerer
from docagent.agent.tools import Evidence, Toolbox, tool_specs

AGENT_PROMPT = """You are a research assistant for questions about the user's documents.
A first search has already been run for you. Look at the results.
- If they clearly contain the answer, reply with the single word DONE and no tool calls.
- Otherwise call search_documents with different wording, or read_page to see a whole page.
Do not answer the question yourself; another step writes the answer from the evidence."""

log = logging.getLogger(__name__)

MAX_ANSWER_ATTEMPTS = 2
REFUSAL = "I could not find a supported answer to this question in the documents."


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class AgentState(TypedDict, total=False):
    question: str
    messages: Annotated[list[AnyMessage], add_messages]
    evidence: Annotated[dict[str, Evidence], _merge]  # sid -> Evidence
    tool_log: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]
    steps: int
    attempts: int
    feedback: str
    draft: AnswerDraft | None


def build_graph(model: BaseChatModel, toolbox: Toolbox, answerer: Answerer, max_agent_steps: int = 3):
    agent_model = model.bind_tools(tool_specs())

    def retrieve(state: AgentState) -> dict:
        args = {"query": state["question"]}
        text, new = toolbox.initial_search(state["question"])
        call = {"name": "search_documents", "args": args, "id": "call_initial"}
        calls = [f"search_documents({state['question']!r})"]
        calls += [f"rewrite_query -> {q!r}" for q in toolbox.rewritten]
        return {
            "messages": [
                HumanMessage(state["question"]),
                AIMessage(content="", tool_calls=[call]),
                ToolMessage(text, tool_call_id="call_initial", name="search_documents"),
            ],
            "evidence": {e.sid: e for e in new},
            "tool_log": calls,
            "steps": 0,
            "attempts": 0,
        }

    def agent(state: AgentState) -> dict:
        response = agent_model.invoke([SystemMessage(AGENT_PROMPT), *state["messages"]])
        return {"messages": [response], "steps": state["steps"] + 1}

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
        return "tools" if wants_tools and state["steps"] <= max_agent_steps else "respond"

    def tools(state: AgentState) -> dict:
        evidence = dict(state.get("evidence", {}))
        messages, log = [], []
        for call in state["messages"][-1].tool_calls:
            text, new = toolbox.run(call["name"], call["args"], evidence)
            evidence.update({e.sid: e for e in new})
            # the ToolMessage must answer the model's own call id
            messages.append(ToolMessage(text, tool_call_id=call["id"], name=call["name"]))
            log.append(f"{call['name']}({', '.join(f'{v!r}' for v in call['args'].values())})")
        return {"messages": messages, "evidence": evidence, "tool_log": log}

    def respond(state: AgentState) -> dict:
        evidence = list(state.get("evidence", {}).values())
        try:
            draft = answerer.answer(state["question"], evidence, state.get("feedback", ""))
        except Exception as exc:  # provider error or output that failed schema validation
            log.warning("answer generation failed", exc_info=True)
            # Only a schema-validation error says something useful to the model; never echo
            # provider errors (which may contain request details) back into the prompt or response.
            is_schema_error = isinstance(exc, ValidationError)
            feedback = f"output did not match the schema: {exc}"[:500] if is_schema_error else ""
            return {
                "draft": None,
                "feedback": feedback,
                "attempts": state["attempts"] + 1,
                "warnings": [f"answer attempt {state['attempts'] + 1} failed ({type(exc).__name__})"],
            }
        return {"draft": draft, "attempts": state["attempts"] + 1}

    def validate(state: AgentState) -> dict:
        draft = state.get("draft")
        if draft is None:
            if state["attempts"] < MAX_ANSWER_ATTEMPTS:
                return {}
            return {"draft": AnswerDraft(answerable=False, answer=REFUSAL, source_ids=[])}
        known = state.get("evidence", {})
        valid = [s for s in dict.fromkeys(draft.source_ids) if s in known]
        warnings = []
        if invalid := [s for s in draft.source_ids if s not in known]:
            warnings.append(f"dropped citations to unknown sources: {invalid}")
        if draft.answerable and not valid:
            if state["attempts"] < MAX_ANSWER_ATTEMPTS:
                ids = ", ".join(known) or "none"
                return {
                    "draft": None,
                    "warnings": warnings,
                    "feedback": f"an answerable answer must cite at least one of these source ids: {ids}",
                }
            return {
                "draft": AnswerDraft(answerable=False, answer=REFUSAL, source_ids=[]),
                "warnings": [*warnings, "refused: answer had no valid citation"],
            }
        return {"draft": draft.model_copy(update={"source_ids": valid}), "warnings": warnings}

    def route_after_validate(state: AgentState) -> str:
        return "respond" if state.get("draft") is None else END

    graph = StateGraph(AgentState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("respond", respond)
    graph.add_node("validate", validate)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "agent")
    graph.add_conditional_edges("agent", route_after_agent, ["tools", "respond"])
    graph.add_edge("tools", "agent")
    graph.add_edge("respond", "validate")
    graph.add_conditional_edges("validate", route_after_validate, ["respond", END])
    return graph.compile()
