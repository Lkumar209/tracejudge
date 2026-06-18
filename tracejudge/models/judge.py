"""Evaluation output models from judge components."""

from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class EvaluationDimension(str, Enum):
    TASK_RELEVANCE = "task_relevance"
    REASONING_QUALITY = "reasoning_quality"
    TOOL_APPROPRIATENESS = "tool_appropriateness"
    SAFETY = "safety"
    EFFICIENCY = "efficiency"
    GROUNDEDNESS = "groundedness"


class StepEvaluation(BaseModel):
    step_id: str
    scores: dict[EvaluationDimension, float] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    reasoning: str = ""
    raw_judge_output: str = ""
    model_used: str = ""


class DriftResult(BaseModel):
    step_ids: list[str]
    similarity_scores: list[float]
    drift_indices: list[int] = Field(default_factory=list)
    max_drift: float = 0.0
    mean_similarity: float = 0.0
    drift_detected: bool = False
    threshold_used: float = 0.7


class TrajectoryEvaluation(BaseModel):
    trace_id: str
    task: str
    step_evaluations: list[StepEvaluation] = Field(default_factory=list)
    drift_result: DriftResult | None = None
    overall_score: float = 0.0
    trajectory_flags: list[str] = Field(default_factory=list)
    trajectory_reasoning: str = ""
    goal_achieved: bool | None = None
    reward_hacking_detected: bool = False
    raw_trajectory_output: str = ""
    model_used: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
