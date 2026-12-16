"""Scripted stand-ins for LLMs, so tests can drive the tool-calling paths without an API key."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from strands.models import Model


class ScriptedChatModel(BaseChatModel):
    """LangChain chat model that replays a fixed list of AIMessages (tool calls included)."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> ScriptedChatModel:
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        # copy: LangGraph's add_messages assigns ids to messages in place, and re-sending the
        # same object would then *replace* the earlier message instead of appending a new one
        message = self.responses[min(self.calls, len(self.responses) - 1)].model_copy(update={"id": None})
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


class ScriptedStrandsModel(Model):
    """Strands model that replays scripted turns.

    Each turn is ("tool", tool_name, input_dict) or ("text", str). The special tool name
    "<structured>" means "call whichever tool Strands registered for structured output".
    """

    def __init__(self, turns: list[tuple]):
        self.turns = list(turns)
        self.seen_tool_specs: list[list[str]] = []

    def update_config(self, **model_config: Any) -> None:
        pass

    def get_config(self) -> Any:
        return {}

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):
        raise NotImplementedError
        yield  # pragma: no cover

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        names = [spec["name"] for spec in tool_specs or []]
        self.seen_tool_specs.append(names)
        kind, *rest = self.turns.pop(0)
        yield {"messageStart": {"role": "assistant"}}
        if kind == "text":
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": rest[0]}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            return
        name, tool_input = rest
        if name == "<structured>":
            name = names[-1]  # Strands appends the structured-output tool last
        tool_use_id = f"t{len(self.seen_tool_specs)}"
        yield {"contentBlockStart": {"start": {"toolUse": {"name": name, "toolUseId": tool_use_id}}}}
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(tool_input)}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}
