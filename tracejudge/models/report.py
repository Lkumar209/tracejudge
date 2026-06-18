"""Report models for evaluation output."""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field

from tracejudge.models.judge import TrajectoryEvaluation
from tracejudge.models.scorer import ScoreBundle


class ReportFormat(str, Enum):
    JSON = "json"
    MARKDOWN = "markdown"
    BOTH = "both"


class EvaluationReport(BaseModel):
    report_id: str
    trace_id: str
    task: str
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    trajectory_evaluation: TrajectoryEvaluation
    score_bundle: ScoreBundle
    summary: str = ""
    recommendations: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
