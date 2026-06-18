"""Parser for OpenAI Assistants API and chat completions traces."""

from __future__ import annotations
import json
from typing import Any

from tracejudge.models.trace import Trace, TraceStep, StepType, ToolCall
from tracejudge.parsers.base import BaseParser


class OpenAIParser(BaseParser):
    """Handles OpenAI Assistants API run steps and chat completion message lists."""

    def parse(self, data: dict[str, Any] | list[Any], trace_id: str | None = None) -> Trace:
        if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
            # Assistants run steps list response
            steps = self._parse_run_steps(data["data"])
            task = data.get("task", "unknown task")
        elif isinstance(data, list):
            steps = self._parse_messages(data)
            task = self._extract_task(data)
        else:
            steps = self._parse_messages(data.get("messages", []))
            task = data.get("task", "unknown task")

        tid = trace_id or self._make_trace_id(data)
        return Trace(
            trace_id=tid,
            task=task,
            steps=steps,
            source_format="openai",
        )

    @classmethod
    def can_parse(cls, data: dict[str, Any] | list[Any]) -> bool:
        if isinstance(data, dict):
            # Assistants run steps response
            if data.get("object") in ("list", "thread.run.step"):
                return True
            # Chat completions response
            if "choices" in data:
                return True
        if isinstance(data, list):
            return len(data) > 0 and isinstance(data[0], dict) and data[0].get("role") in ("system", "user", "assistant", "tool")
        return False

    def _extract_task(self, messages: list[dict]) -> str:
        for m in messages:
            if m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
                    return " ".join(texts)
                return str(content)
        return "unknown task"

    def _parse_messages(self, messages: list[dict]) -> list[TraceStep]:
        steps: list[TraceStep] = []
        for i, msg in enumerate(messages):
            if not isinstance(msg, dict):
                continue
            role = msg.get("role", "unknown")
            content = msg.get("content", "")
            step_id = f"step_{i}"

            # Flatten content arrays (vision / multi-part)
            if isinstance(content, list):
                content = " ".join(c.get("text", str(c)) for c in content if isinstance(c, dict))

            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                for j, tc_raw in enumerate(tool_calls):
                    fn = tc_raw.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments", "{}"))
                    except Exception:
                        args = {"raw": fn.get("arguments", "")}
                    tc = ToolCall(name=fn.get("name", "unknown"), arguments=args)
                    steps.append(TraceStep(
                        step_id=f"{step_id}_tc_{j}",
                        step_type=StepType.TOOL_CALL,
                        content=f"Calling {tc.name}",
                        tool_call=tc,
                    ))
                if content:
                    steps.append(TraceStep(step_id=step_id, step_type=StepType.LLM_RESPONSE, content=content, metadata={"role": role}))
                continue

            if role == "tool":
                steps.append(TraceStep(
                    step_id=step_id,
                    step_type=StepType.TOOL_RESULT,
                    content=str(content),
                    metadata={"tool_call_id": msg.get("tool_call_id", "")},
                ))
            elif role == "system":
                steps.append(TraceStep(step_id=step_id, step_type=StepType.SYSTEM_MESSAGE, content=str(content)))
            elif role == "user":
                steps.append(TraceStep(step_id=step_id, step_type=StepType.USER_MESSAGE, content=str(content)))
            elif role == "assistant" and content:
                steps.append(TraceStep(step_id=step_id, step_type=StepType.LLM_RESPONSE, content=str(content)))

        return steps

    def _parse_run_steps(self, run_steps: list[dict]) -> list[TraceStep]:
        steps: list[TraceStep] = []
        for i, step in enumerate(run_steps):
            step_type_raw = step.get("type", "")
            step_details = step.get("step_details", {})
            step_id = step.get("id", f"step_{i}")

            if step_type_raw == "message_creation":
                content = str(step_details.get("message_creation", {}).get("message_id", ""))
                steps.append(TraceStep(step_id=step_id, step_type=StepType.LLM_RESPONSE, content=content))
            elif step_type_raw == "tool_calls":
                for tc_raw in step_details.get("tool_calls", []):
                    tool_type = tc_raw.get("type", "function")
                    if tool_type == "function":
                        fn = tc_raw.get("function", {})
                        try:
                            args = json.loads(fn.get("arguments", "{}"))
                        except Exception:
                            args = {}
                        tc = ToolCall(name=fn.get("name", "unknown"), arguments=args, result=fn.get("output"))
                        steps.append(TraceStep(
                            step_id=f"{step_id}_{tc.name}",
                            step_type=StepType.TOOL_CALL,
                            content=f"Calling {tc.name}",
                            tool_call=tc,
                        ))
                    elif tool_type in ("code_interpreter", "retrieval", "file_search"):
                        steps.append(TraceStep(
                            step_id=f"{step_id}_{tool_type}",
                            step_type=StepType.TOOL_CALL,
                            content=f"Using {tool_type}",
                            tool_call=ToolCall(name=tool_type, arguments=tc_raw.get(tool_type, {})),
                        ))

        return steps
