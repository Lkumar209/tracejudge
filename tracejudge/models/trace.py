"""Core data models for agent traces."""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field, model_validator


class StepType(str, Enum):
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    LLM_RESPONSE = "llm_response"
    USER_MESSAGE = "user_message"
    SYSTEM_MESSAGE = "system_message"
    ACTION = "action"
    OBSERVATION = "observation"


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: str | None = None
    duration_ms: float | None = None


class TraceStep(BaseModel):
    step_id: str
    step_type: StepType
    content: str
    timestamp: datetime | None = None
    tool_call: ToolCall | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tokens_used: int | None = None
    model: str | None = None

    @model_validator(mode="after")
    def validate_tool_step(self) -> TraceStep:
        if self.step_type == StepType.TOOL_CALL and self.tool_call is None:
            raise ValueError("tool_call must be set when step_type is TOOL_CALL")
        return self


class Trace(BaseModel):
    trace_id: str
    task: str
    steps: list[TraceStep] = Field(default_factory=list)
    source_format: str = "custom"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime | None = None
    total_tokens: int | None = None
    success: bool | None = None

    @property
    def num_steps(self) -> int:
        return len(self.steps)

    @property
    def tool_calls(self) -> list[TraceStep]:
        return [s for s in self.steps if s.step_type == StepType.TOOL_CALL]

    @property
    def reasoning_steps(self) -> list[TraceStep]:
        return [s for s in self.steps if s.step_type == StepType.REASONING]

    def get_step_content_sequence(self) -> list[str]:
        return [step.content for step in self.steps]
