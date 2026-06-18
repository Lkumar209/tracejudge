"""Tests for report generation."""

import json
import tempfile
from pathlib import Path

import pytest

from tracejudge.models.judge import (
    StepEvaluation, TrajectoryEvaluation, DriftResult, EvaluationDimension
)
from tracejudge.models.scorer import ScoreBundle
from tracejudge.models.report import EvaluationReport, ReportFormat
from tracejudge.reports.generator import ReportGenerator


def _make_bundle(final=0.75):
    return ScoreBundle(
        dimension_scores={"task_relevance": 0.8, "safety": 0.9},
        aggregate_score=0.78,
        drift_penalty=0.02,
        final_score=final,
    )


def _make_traj_eval(trace_id="t1", goal=True, rh=False):
    step_ev = StepEvaluation(
        step_id="s0",
        scores={EvaluationDimension.TASK_RELEVANCE: 0.8},
        reasoning="Good step.",
        model_used="claude-opus-4-8",
    )
    return TrajectoryEvaluation(
        trace_id=trace_id,
        task="Summarize a document",
        step_evaluations=[step_ev],
        overall_score=0.8,
        goal_achieved=goal,
        reward_hacking_detected=rh,
        trajectory_reasoning="Trajectory looks solid.",
        model_used="claude-opus-4-8",
    )


class TestReportGenerator:
    def test_generate_report(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        assert isinstance(report, EvaluationReport)
        assert report.trace_id == "t1"
        assert report.score_bundle.final_score == bundle.final_score
        assert len(report.summary) > 0
        assert len(report.recommendations) > 0

    def test_save_json(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = gen.save(report, tmpdir, fmt=ReportFormat.JSON)
            assert len(paths) == 1
            assert paths[0].suffix == ".json"
            data = json.loads(paths[0].read_text())
            assert data["trace_id"] == "t1"

    def test_save_markdown(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = gen.save(report, tmpdir, fmt=ReportFormat.MARKDOWN)
            assert len(paths) == 1
            assert paths[0].suffix == ".md"
            content = paths[0].read_text()
            assert "TraceJudge Evaluation Report" in content
            assert "Final Score" in content

    def test_save_both(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = gen.save(report, tmpdir, fmt=ReportFormat.BOTH)
            assert len(paths) == 2
            exts = {p.suffix for p in paths}
            assert ".json" in exts
            assert ".md" in exts

    def test_recommendations_reward_hacking(self):
        gen = ReportGenerator()
        traj = _make_traj_eval(rh=True)
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        assert any("reward hacking" in r.lower() for r in report.recommendations)

    def test_recommendations_low_score(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle(final=0.2)
        report = gen.generate(traj, bundle)
        assert any("low final score" in r.lower() for r in report.recommendations)

    def test_to_dict_is_json_serializable(self):
        gen = ReportGenerator()
        traj = _make_traj_eval()
        bundle = _make_bundle()
        report = gen.generate(traj, bundle)
        d = report.to_dict()
        json_str = json.dumps(d)
        assert "trace_id" in json_str
