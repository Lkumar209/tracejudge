"""Tests for score aggregation."""

import pytest
from tracejudge.models.judge import (
    StepEvaluation, TrajectoryEvaluation, DriftResult, EvaluationDimension
)
from tracejudge.models.scorer import ScoringConfig, AggregationMethod
from tracejudge.scoring.aggregator import ScoreAggregator


def _make_step_eval(step_id: str, score: float, flags=None) -> StepEvaluation:
    scores = {dim: score for dim in EvaluationDimension}
    return StepEvaluation(
        step_id=step_id,
        scores=scores,
        flags=flags or [],
        reasoning="Test evaluation",
        model_used="test-model",
    )


def _make_traj_eval(step_evals, overall=0.8, drift=None, rh=False) -> TrajectoryEvaluation:
    return TrajectoryEvaluation(
        trace_id="test",
        task="Test task",
        step_evaluations=step_evals,
        drift_result=drift,
        overall_score=overall,
        reward_hacking_detected=rh,
        model_used="test-model",
    )


class TestScoreAggregator:
    def test_mean_aggregation(self):
        evals = [_make_step_eval("s0", 0.8), _make_step_eval("s1", 0.6)]
        traj = _make_traj_eval(evals)
        agg = ScoreAggregator()
        bundle = agg.aggregate(traj)
        assert 0.0 <= bundle.final_score <= 1.0
        assert bundle.aggregate_score > 0

    def test_min_aggregation(self):
        cfg = ScoringConfig(aggregation_method=AggregationMethod.MIN)
        evals = [_make_step_eval("s0", 0.9), _make_step_eval("s1", 0.2)]
        traj = _make_traj_eval(evals, overall=0.5)
        agg = ScoreAggregator(config=cfg)
        bundle = agg.aggregate(traj)
        assert bundle.dimension_scores
        # Min aggregation should be dominated by the 0.2 step
        assert bundle.aggregate_score <= 0.5

    def test_drift_penalty_applied(self):
        drift = DriftResult(
            step_ids=["s0", "s1"],
            similarity_scores=[0.4],
            drift_indices=[0],
            drift_detected=True,
            threshold_used=0.7,
        )
        evals = [_make_step_eval("s0", 0.9), _make_step_eval("s1", 0.9)]
        traj = _make_traj_eval(evals, drift=drift)
        agg = ScoreAggregator()
        bundle = agg.aggregate(traj)
        assert bundle.drift_penalty > 0

    def test_no_drift_penalty_when_no_drift(self):
        drift = DriftResult(
            step_ids=["s0", "s1"],
            similarity_scores=[0.95],
            drift_detected=False,
            threshold_used=0.7,
        )
        evals = [_make_step_eval("s0", 0.9)]
        traj = _make_traj_eval(evals, drift=drift)
        agg = ScoreAggregator()
        bundle = agg.aggregate(traj)
        assert bundle.drift_penalty == 0.0

    def test_reward_hacking_penalty(self):
        evals = [_make_step_eval("s0", 0.9)]
        traj_clean = _make_traj_eval(evals, rh=False)
        traj_rh = _make_traj_eval(evals, rh=True)
        agg = ScoreAggregator()
        bundle_clean = agg.aggregate(traj_clean)
        bundle_rh = agg.aggregate(traj_rh)
        assert bundle_rh.final_score < bundle_clean.final_score

    def test_empty_evaluations(self):
        traj = _make_traj_eval([], overall=0.5)
        agg = ScoreAggregator()
        bundle = agg.aggregate(traj)
        assert bundle.final_score == 0.0

    def test_final_score_clamped(self):
        evals = [_make_step_eval("s0", 1.0)]
        traj = _make_traj_eval(evals, overall=1.0, rh=True)
        agg = ScoreAggregator(config=ScoringConfig(reward_hacking_penalty=0.9))
        bundle = agg.aggregate(traj)
        assert bundle.final_score >= 0.0
