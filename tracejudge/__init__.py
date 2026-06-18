"""TraceJudge: Research-grade LLM-as-judge evaluation framework for agentic pipelines."""

from tracejudge.models.trace import Trace, TraceStep
from tracejudge.models.judge import StepEvaluation, TrajectoryEvaluation
from tracejudge.models.scorer import ScoringConfig, AggregationMethod
from tracejudge.models.report import EvaluationReport

__version__ = "0.1.0"
__all__ = [
    "Trace",
    "TraceStep",
    "StepEvaluation",
    "TrajectoryEvaluation",
    "ScoringConfig",
    "AggregationMethod",
    "EvaluationReport",
]
