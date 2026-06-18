"""Parser for the TraceJudge custom/canonical trace format."""

from __future__ import annotations
from typing import Any

from tracejudge.models.trace import Trace, TraceStep, StepType, ToolCall
from tracejudge.parsers.base import BaseParser


class CustomParser(BaseParser):
    """Parses the native TraceJudge JSON format."""

    def parse(self, data: dict[str, Any] | list[Any], trace_id: str | None = None) -> Trace:
        if isinstance(data, list):
            # Bare list of step dicts
            steps = [self._parse_step(s, i) for i, s in enumerate(data)]
            task = "unknown task"
            tid = trace_id or self._make_trace_id(data)
            return Trace(trace_id=tid, task=task, steps=steps, source_format="custom")

        steps = [self._parse_step(s, i) for i, s in enumerate(data.get("steps", []))]
        return Trace(
            trace_id=trace_id or data.get("trace_id", self._make_trace_id(data)),
            task=data.get("task", "unknown task"),
            steps=steps,
            source_format=data.get("source_format", "custom"),
            metadata=data.get("metadata", {}),
            success=data.get("success"),
        )

    @classmethod
    def can_parse(cls, data: dict[str, Any] | list[Any]) -> bool:
        if isinstance(data, dict):
            return "steps" in data and "task" in data
        if isinstance(data, list):
            return len(data) > 0 and isinstance(data[0], dict) and "step_type" in data[0]
        return False

    def _parse_step(self, raw: dict, idx: int) -> TraceStep:
        tc_raw = raw.get("tool_call")
        tc = None
        if tc_raw and isinstance(tc_raw, dict):
            tc = ToolCall(
                name=tc_raw.get("name", "unknown"),
                arguments=tc_raw.get("arguments", {}),
                result=tc_raw.get("result"),
                error=tc_raw.get("error"),
            )

        try:
            step_type = StepType(raw.get("step_type", StepType.LLM_RESPONSE))
        except ValueError:
            step_type = StepType.LLM_RESPONSE

        return TraceStep(
            step_id=raw.get("step_id", f"step_{idx}"),
            step_type=step_type,
            content=raw.get("content", ""),
            tool_call=tc,
            metadata=raw.get("metadata", {}),
            tokens_used=raw.get("tokens_used"),
            model=raw.get("model"),
        )
