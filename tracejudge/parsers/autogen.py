"""Parser for Microsoft AutoGen multi-agent traces."""

from __future__ import annotations
from typing import Any

from tracejudge.models.trace import Trace, TraceStep, StepType, ToolCall
from tracejudge.parsers.base import BaseParser


class AutoGenParser(BaseParser):
    """Handles AutoGen chat history format."""

    def parse(self, data: dict[str, Any] | list[Any], trace_id: str | None = None) -> Trace:
        if isinstance(data, dict):
            messages = data.get("messages", data.get("chat_history", []))
            task = data.get("task", data.get("problem", "unknown task"))
        else:
            messages = data
            task = self._extract_task(data)

        steps = self._parse_messages(messages)
        tid = trace_id or self._make_trace_id(data)
        return Trace(
            trace_id=tid,
            task=task,
            steps=steps,
            source_format="autogen",
        )

    @classmethod
    def can_parse(cls, data: dict[str, Any] | list[Any]) -> bool:
        if isinstance(data, dict):
            return "chat_history" in data or ("messages" in data and any(
                m.get("role") in ("assistant", "user") for m in data.get("messages", []) if isinstance(m, dict)
            ))
        if isinstance(data, list):
            return len(data) > 0 and isinstance(data[0], dict) and "name" in data[0] and "content" in data[0]
        return False

    def _extract_task(self, messages: list[dict]) -> str:
        for m in messages:
            if m.get("role") == "user" or m.get("name") == "user_proxy":
                return str(m.get("content", "unknown task"))
        return "unknown task"

    def _parse_messages(self, messages: list[dict]) -> list[TraceStep]:
        steps: list[TraceStep] = []
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue

            role = msg.get("role", msg.get("name", "unknown"))
            content = msg.get("content", "")
            step_id = f"step_{i}"

            # Tool call blocks embedded in assistant messages
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                for j, tc_raw in enumerate(tool_calls):
                    fn = tc_raw.get("function", {})
                    import json as _json
                    try:
                        args = _json.loads(fn.get("arguments", "{}"))
                    except Exception:
                        args = {"raw": fn.get("arguments", "")}
                    tc = ToolCall(name=fn.get("name", "unknown"), arguments=args)
                    steps.append(TraceStep(
                        step_id=f"{step_id}_tc_{j}",
                        step_type=StepType.TOOL_CALL,
                        content=f"Tool call: {tc.name}",
                        tool_call=tc,
                        metadata={"role": role},
                    ))
                continue

            # Tool result message
            if msg.get("role") == "tool":
                steps.append(TraceStep(
                    step_id=step_id,
                    step_type=StepType.TOOL_RESULT,
                    content=str(content),
                    metadata={"tool_call_id": msg.get("tool_call_id", "")},
                ))
                continue

            step_type = StepType.USER_MESSAGE if role in ("user", "user_proxy", "human") else StepType.LLM_RESPONSE
            if content:
                steps.append(TraceStep(
                    step_id=step_id,
                    step_type=step_type,
                    content=str(content),
                    metadata={"role": role},
                ))

        return steps
