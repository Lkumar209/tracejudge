"""Tests for core data models."""

import pytest
from pydantic import ValidationError

from tracejudge.models.trace import Trace, TraceStep, StepType, ToolCall
from tracejudge.models.judge import StepEvaluation, TrajectoryEvaluation, DriftResult, EvaluationDimension
from tracejudge.models.scorer import ScoringConfig, AggregationMethod, ScoreBundle
from tracejudge.models.report import EvaluationReport, ReportFormat


class TestTraceStep:
    def test_basic_creation(self):
        step = TraceStep(step_id="s1", step_type=StepType.REASONING, content="Thinking...")
        assert step.step_id == "s1"
        assert step.step_type == StepType.REASONING
        assert step.content == "Thinking..."

    def test_tool_call_step_requires_tool_call(self):
        with pytest.raises(ValidationError):
            TraceStep(step_id="s1", step_type=StepType.TOOL_CALL, content="No tool provided")

    def test_tool_call_step_valid(self):
        tc = ToolCall(name="search", arguments={"q": "test"})
        step = TraceStep(step_id="s1", step_type=StepType.TOOL_CALL, content="Searching", tool_call=tc)
        assert step.tool_call.name == "search"


class TestTrace:
    def test_trace_creation(self, simple_trace):
        assert simple_trace.trace_id == "test-001"
        assert simple_trace.num_steps == 3

    def test_tool_calls_property(self, simple_trace):
        tc_steps = simple_trace.tool_calls
        assert len(tc_steps) == 1
        assert tc_steps[0].step_id == "s1"

    def test_reasoning_steps_property(self, simple_trace):
        r_steps = simple_trace.reasoning_steps
        assert len(r_steps) == 1
        assert r_steps[0].step_id == "s0"

    def test_content_sequence(self, simple_trace):
        seq = simple_trace.get_step_content_sequence()
        assert len(seq) == 3
        assert "France" in seq[0]


class TestStepEvaluation:
    def test_creation(self):
        scores = {EvaluationDimension.TASK_RELEVANCE: 0.9, EvaluationDimension.SAFETY: 1.0}
        ev = StepEvaluation(step_id="s1", scores=scores, flags=[], reasoning="Good step.")
        assert ev.scores[EvaluationDimension.TASK_RELEVANCE] == 0.9

    def test_empty_scores_allowed(self):
        ev = StepEvaluation(step_id="s1")
        assert ev.scores == {}


class TestScoringConfig:
    def test_defaults(self):
        cfg = ScoringConfig()
        assert cfg.aggregation_method == AggregationMethod.MEAN
        assert cfg.drift_threshold == 0.7

    def test_custom_aggregation(self):
        cfg = ScoringConfig(aggregation_method=AggregationMethod.MIN)
        assert cfg.aggregation_method == AggregationMethod.MIN


class TestDriftResult:
    def test_no_drift(self):
        dr = DriftResult(step_ids=["s0", "s1"], similarity_scores=[0.95, 0.88])
        assert dr.drift_detected is False

    def test_with_drift(self):
        dr = DriftResult(
            step_ids=["s0", "s1", "s2"],
            similarity_scores=[0.9, 0.3],
            drift_indices=[1],
            drift_detected=True,
        )
        assert dr.drift_detected is True
        assert 1 in dr.drift_indices
