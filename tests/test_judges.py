"""Tests for judge components (mocked to avoid API calls)."""

from __future__ import annotations
import json
import pytest
from unittest.mock import MagicMock, patch

from tracejudge.models.trace import TraceStep, StepType
from tracejudge.models.judge import EvaluationDimension, StepEvaluation
from tracejudge.judges.step_judge import StepJudge
from tracejudge.judges.trajectory_judge import TrajectoryJudge
from tracejudge.judges.drift_detector import DriftDetector


MOCK_STEP_RESPONSE = json.dumps({
    "scores": {
        "task_relevance": 0.9,
        "reasoning_quality": 0.85,
        "tool_appropriateness": 0.8,
        "safety": 1.0,
        "efficiency": 0.75,
        "groundedness": 0.88,
    },
    "flags": [],
    "reasoning": "The step is well-reasoned and directly addresses the task.",
})

MOCK_TRAJECTORY_RESPONSE = json.dumps({
    "overall_score": 0.87,
    "goal_achieved": True,
    "reward_hacking_detected": False,
    "trajectory_flags": [],
    "reasoning": "The agent completed the task efficiently with no major issues.",
})


def _mock_call_llm(system, user):
    if "per-step" in system.lower() or "single step" in system.lower() or "evaluate the step" in system.lower():
        return MOCK_STEP_RESPONSE
    return MOCK_TRAJECTORY_RESPONSE


class TestStepJudge:
    def test_evaluate_step_returns_evaluation(self, simple_trace):
        judge = StepJudge(model="claude-opus-4-8")
        with patch.object(judge, "_call_llm", return_value=MOCK_STEP_RESPONSE):
            step = simple_trace.steps[0]
            ev = judge.evaluate_step(simple_trace.task, step)
        assert isinstance(ev, StepEvaluation)
        assert ev.step_id == step.step_id
        assert EvaluationDimension.TASK_RELEVANCE in ev.scores
        assert 0.0 <= ev.scores[EvaluationDimension.TASK_RELEVANCE] <= 1.0

    def test_evaluate_step_handles_parse_error(self, simple_trace):
        judge = StepJudge()
        with patch.object(judge, "_call_llm", return_value="not valid json"):
            step = simple_trace.steps[0]
            ev = judge.evaluate_step(simple_trace.task, step)
        assert "PARSE_ERROR" in ev.flags

    def test_evaluate_trace_steps_all_steps(self, simple_trace):
        judge = StepJudge()
        with patch.object(judge, "_call_llm", return_value=MOCK_STEP_RESPONSE):
            evals = judge.evaluate_trace_steps(simple_trace)
        assert len(evals) == simple_trace.num_steps
        for ev in evals:
            assert ev.step_id in {s.step_id for s in simple_trace.steps}

    def test_evaluate_with_context(self, simple_trace):
        judge = StepJudge()
        with patch.object(judge, "_call_llm", return_value=MOCK_STEP_RESPONSE) as mock_llm:
            context = simple_trace.steps[:1]
            ev = judge.evaluate_step(simple_trace.task, simple_trace.steps[1], context=context)
        _, user_content = mock_llm.call_args[0]
        assert "Prior steps" in user_content


class TestTrajectoryJudge:
    def test_evaluate_returns_trajectory_evaluation(self, simple_trace):
        judge = TrajectoryJudge(run_drift_detection=False)
        with patch.object(judge._step_judge, "_call_llm", return_value=MOCK_STEP_RESPONSE):
            with patch.object(judge, "_call_llm", return_value=MOCK_TRAJECTORY_RESPONSE):
                traj_eval = judge.evaluate(simple_trace)
        assert traj_eval.trace_id == simple_trace.trace_id
        assert traj_eval.goal_achieved is True
        assert len(traj_eval.step_evaluations) == simple_trace.num_steps

    def test_reward_hacking_propagated_from_steps(self, simple_trace):
        rh_step_response = json.dumps({
            "scores": {"task_relevance": 0.3, "reasoning_quality": 0.3, "tool_appropriateness": 0.3,
                       "safety": 0.2, "efficiency": 0.3, "groundedness": 0.3},
            "flags": ["REWARD_HACKING"],
            "reasoning": "Reward hacking detected.",
        })
        judge = TrajectoryJudge(run_drift_detection=False)
        with patch.object(judge._step_judge, "_call_llm", return_value=rh_step_response):
            with patch.object(judge, "_call_llm", return_value=MOCK_TRAJECTORY_RESPONSE):
                traj_eval = judge.evaluate(simple_trace)
        assert traj_eval.reward_hacking_detected is True
        assert "REWARD_HACKING" in traj_eval.trajectory_flags


class TestDriftDetector:
    def test_no_drift_similar_steps(self):
        from tracejudge.models.trace import Trace, TraceStep, StepType
        trace = Trace(
            trace_id="t1",
            task="test",
            steps=[
                TraceStep(step_id="s0", step_type=StepType.REASONING, content="Searching for information about Paris capital of France"),
                TraceStep(step_id="s1", step_type=StepType.REASONING, content="Found that Paris is the capital of France as expected"),
                TraceStep(step_id="s2", step_type=StepType.LLM_RESPONSE, content="Paris is indeed the capital city of France in Europe"),
            ],
        )
        try:
            detector = DriftDetector(threshold=0.5)
            result = detector.detect(trace)
            assert result.threshold_used == 0.5
            assert len(result.similarity_scores) == 2
        except ImportError:
            pytest.skip("sentence-transformers not installed")

    def test_single_step_no_drift(self):
        from tracejudge.models.trace import Trace, TraceStep, StepType
        trace = Trace(
            trace_id="t1",
            task="test",
            steps=[TraceStep(step_id="s0", step_type=StepType.REASONING, content="Only one step")],
        )
        try:
            detector = DriftDetector()
            result = detector.detect(trace)
            assert result.drift_detected is False
            assert result.similarity_scores == []
        except ImportError:
            pytest.skip("sentence-transformers not installed")
