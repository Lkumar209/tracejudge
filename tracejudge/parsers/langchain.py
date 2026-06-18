"""Parser for LangChain agent traces (callbacks / run format)."""

from __future__ import annotations
from typing import Any

from tracejudge.models.trace import Trace, TraceStep, StepType, ToolCall
from tracejudge.parsers.base import BaseParser


class LangChainParser(BaseParser):
    """Handles LangChain AgentExecutor callback logs and run dicts."""

    def parse(self, data: dict[str, Any] | list[Any], trace_id: str | None = None) -> Trace:
        if isinstance(data, list):
            steps = self._parse_callback_list(data)
            task = self._extract_task_from_list(data)
        else:
            steps = self._parse_run_dict(data)
            task = data.get("input", data.get("inputs", {}).get("input", "unknown task"))
            if isinstance(task, dict):
                task = str(task)

        tid = trace_id or self._make_trace_id(data)
        return Trace(
            trace_id=tid,
            task=task,
            steps=steps,
            source_format="langchain",
        )

    @classmethod
    def can_parse(cls, data: dict[str, Any] | list[Any]) -> bool:
        if isinstance(data, list):
            return len(data) > 0 and isinstance(data[0], dict) and "event" in data[0]
        if isinstance(data, dict):
            return "intermediary_steps" in data or "intermediate_steps" in data
        return False

    def _extract_task_from_list(self, events: list[dict]) -> str:
        for event in events:
            if event.get("event") == "on_chain_start":
                inp = event.get("data", {}).get("input", {})
                if isinstance(inp, dict):
                    return inp.get("input", str(inp))
                return str(inp)
        return "unknown task"

    def _parse_callback_list(self, events: list[dict]) -> list[TraceStep]:
        steps: list[TraceStep] = []
        for i, event in enumerate(events):
            etype = event.get("event", "")
            data = event.get("data", {})
            step_id = f"step_{i}"

            if etype == "on_chat_model_start":
                content = str(data.get("input", {}).get("messages", ""))
                steps.append(TraceStep(step_id=step_id, step_type=StepType.LLM_RESPONSE, content=content))
            elif etype == "on_chat_model_end":
                output = data.get("output", {})
                content = output.get("content", "") if isinstance(output, dict) else str(output)
                steps.append(TraceStep(step_id=step_id, step_type=StepType.LLM_RESPONSE, content=content))
            elif etype == "on_tool_start":
                tool_name = event.get("name", "unknown_tool")
                tool_input = data.get("input", {})
                tc = ToolCall(name=tool_name, arguments=tool_input if isinstance(tool_input, dict) else {"input": str(tool_input)})
                steps.append(TraceStep(step_id=step_id, step_type=StepType.TOOL_CALL, content=f"Calling {tool_name}", tool_call=tc))
            elif etype == "on_tool_end":
                tool_name = event.get("name", "unknown_tool")
                output = data.get("output", "")
                steps.append(TraceStep(step_id=step_id, step_type=StepType.TOOL_RESULT, content=str(output), metadata={"tool": tool_name}))

        return steps

    def _parse_run_dict(self, data: dict) -> list[TraceStep]:
        steps: list[TraceStep] = []
        intermediate = data.get("intermediate_steps", data.get("intermediary_steps", []))
        for i, step in enumerate(intermediate):
            if isinstance(step, (list, tuple)) and len(step) == 2:
                action, observation = step
                if isinstance(action, dict):
                    tc = ToolCall(
                        name=action.get("tool", "unknown"),
                        arguments=action.get("tool_input", {}),
                        result=observation,
                    )
                    steps.append(TraceStep(
                        step_id=f"step_{i}_action",
                        step_type=StepType.TOOL_CALL,
                        content=action.get("log", f"Calling {tc.name}"),
                        tool_call=tc,
                    ))
                steps.append(TraceStep(
                    step_id=f"step_{i}_obs",
                    step_type=StepType.OBSERVATION,
                    content=str(observation),
                ))

        output = data.get("output", "")
        if output:
            steps.append(TraceStep(step_id=f"step_{len(steps)}_final", step_type=StepType.LLM_RESPONSE, content=str(output)))

        return steps
