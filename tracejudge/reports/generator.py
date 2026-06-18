"""Report generation: JSON and Markdown outputs."""

from __future__ import annotations
import json
import uuid
from pathlib import Path

from tracejudge.models.judge import TrajectoryEvaluation
from tracejudge.models.scorer import ScoreBundle
from tracejudge.models.report import EvaluationReport, ReportFormat


class ReportGenerator:
    """Generate evaluation reports from trajectory evaluations."""

    def generate(
        self,
        traj_eval: TrajectoryEvaluation,
        score_bundle: ScoreBundle,
    ) -> EvaluationReport:
        summary = self._build_summary(traj_eval, score_bundle)
        recommendations = self._build_recommendations(traj_eval, score_bundle)

        return EvaluationReport(
            report_id=str(uuid.uuid4())[:8],
            trace_id=traj_eval.trace_id,
            task=traj_eval.task,
            trajectory_evaluation=traj_eval,
            score_bundle=score_bundle,
            summary=summary,
            recommendations=recommendations,
        )

    def save(
        self,
        report: EvaluationReport,
        output_dir: str | Path,
        fmt: ReportFormat = ReportFormat.BOTH,
    ) -> list[Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        saved: list[Path] = []

        if fmt in (ReportFormat.JSON, ReportFormat.BOTH):
            p = out / f"{report.trace_id}_report.json"
            p.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
            saved.append(p)

        if fmt in (ReportFormat.MARKDOWN, ReportFormat.BOTH):
            p = out / f"{report.trace_id}_report.md"
            p.write_text(self._to_markdown(report), encoding="utf-8")
            saved.append(p)

        return saved

    def _build_summary(self, traj: TrajectoryEvaluation, score: ScoreBundle) -> str:
        status = "PASSED" if (traj.goal_achieved is True) else ("FAILED" if traj.goal_achieved is False else "UNKNOWN")
        flags_str = ", ".join(traj.trajectory_flags) if traj.trajectory_flags else "none"
        return (
            f"Trace '{traj.trace_id}' evaluated {len(traj.step_evaluations)} steps. "
            f"Final score: {score.final_score:.3f}. Goal: {status}. "
            f"Trajectory flags: {flags_str}. "
            f"Drift detected: {traj.drift_result.drift_detected if traj.drift_result else False}."
        )

    def _build_recommendations(self, traj: TrajectoryEvaluation, score: ScoreBundle) -> list[str]:
        recs: list[str] = []
        if traj.reward_hacking_detected:
            recs.append("Review agent objective alignment — reward hacking behavior detected.")
        if traj.drift_result and traj.drift_result.drift_detected:
            n = len(traj.drift_result.drift_indices)
            recs.append(f"Investigate {n} semantic drift point(s); agent may be losing task focus.")
        if score.final_score < 0.4:
            recs.append("Low final score — consider revising agent instructions or tool availability.")
        if "HALLUCINATION" in {f for ev in traj.step_evaluations for f in ev.flags}:
            recs.append("Hallucination flags detected in step evaluations — add grounding mechanisms.")
        if score.drift_penalty > 0:
            recs.append(f"Drift penalty of {score.drift_penalty:.3f} applied — reduce topic switching.")
        if not recs:
            recs.append("No critical issues found. Continue monitoring for regressions.")
        return recs

    def _to_markdown(self, report: EvaluationReport) -> str:
        traj = report.trajectory_evaluation
        score = report.score_bundle
        lines: list[str] = [
            f"# TraceJudge Evaluation Report",
            f"",
            f"**Report ID:** {report.report_id}  ",
            f"**Trace ID:** {report.trace_id}  ",
            f"**Generated:** {report.generated_at.isoformat()}  ",
            f"",
            f"## Task",
            f"> {report.task}",
            f"",
            f"## Summary",
            f"{report.summary}",
            f"",
            f"## Scores",
            f"| Dimension | Score |",
            f"|-----------|-------|",
        ]

        for dim, val in score.dimension_scores.items():
            lines.append(f"| {dim} | {val:.3f} |")

        lines += [
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Aggregate Score | {score.aggregate_score:.3f} |",
            f"| Drift Penalty | -{score.drift_penalty:.3f} |",
            f"| **Final Score** | **{score.final_score:.3f}** |",
            f"",
            f"## Trajectory Evaluation",
            f"- **Goal Achieved:** {traj.goal_achieved}",
            f"- **Reward Hacking:** {traj.reward_hacking_detected}",
            f"- **Flags:** {', '.join(traj.trajectory_flags) or 'none'}",
            f"",
            f"### Reasoning",
            f"{traj.trajectory_reasoning}",
            f"",
        ]

        if traj.drift_result:
            dr = traj.drift_result
            lines += [
                f"## Semantic Drift",
                f"- **Drift Detected:** {dr.drift_detected}",
                f"- **Mean Similarity:** {dr.mean_similarity:.3f}",
                f"- **Threshold:** {dr.threshold_used}",
                f"- **Drift Points:** {dr.drift_indices}",
                f"",
            ]

        lines += [
            f"## Per-Step Evaluations",
            f"",
        ]
        for ev in traj.step_evaluations:
            lines.append(f"### Step `{ev.step_id}`")
            lines.append(f"**Flags:** {', '.join(ev.flags) or 'none'}")
            if ev.scores:
                lines.append(f"| Dimension | Score |")
                lines.append(f"|-----------|-------|")
                for dim, val in ev.scores.items():
                    lines.append(f"| {dim.value if hasattr(dim, 'value') else dim} | {val:.3f} |")
            lines.append(f"")
            lines.append(f"*{ev.reasoning}*")
            lines.append(f"")

        lines += [
            f"## Recommendations",
            f"",
        ]
        for i, rec in enumerate(report.recommendations, 1):
            lines.append(f"{i}. {rec}")

        lines.append("")
        lines.append("---")
        lines.append("*Generated by [TraceJudge](https://github.com/Lkumar209/tracejudge)*")

        return "\n".join(lines)
