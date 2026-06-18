"""Trajectory-level LLM judge."""

from __future__ import annotations

from tracejudge.judges.base import BaseJudge
from tracejudge.judges.step_judge import StepJudge
from tracejudge.judges.drift_detector import DriftDetector
from tracejudge.models.trace import Trace
from tracejudge.models.judge import TrajectoryEvaluation, StepEvaluation
from tracejudge.models.scorer import ScoringConfig
from tracejudge.prompts.trajectory_eval import TRAJECTORY_EVAL_SYSTEM, build_trajectory_eval_prompt


class TrajectoryJudge(BaseJudge):
    """Orchestrate full trajectory evaluation: per-step + drift + holistic."""

    def __init__(
        self,
        model: str | None = None,
        scoring_config: ScoringConfig | None = None,
        run_drift_detection: bool = True,
    ) -> None:
        from tracejudge.judges.base import DEFAULT_MODEL
        super().__init__(model=model or DEFAULT_MODEL)
        self.scoring_config = scoring_config or ScoringConfig()
        self.run_drift_detection = run_drift_detection
        self._step_judge = StepJudge(model=self.model)
        self._drift_detector = DriftDetector(threshold=self.scoring_config.drift_threshold) if run_drift_detection else None

    def evaluate(self, trace: Trace) -> TrajectoryEvaluation:
        # Per-step evaluation
        step_evals: list[StepEvaluation] = self._step_judge.evaluate_trace_steps(trace)

        # Drift detection
        drift_result = None
        if self._drift_detector and trace.num_steps >= self.scoring_config.min_steps_for_trajectory:
            drift_result = self._drift_detector.detect(trace)

        # Holistic trajectory evaluation
        user_prompt = build_trajectory_eval_prompt(trace, step_evals)
        raw = self._call_llm(TRAJECTORY_EVAL_SYSTEM, user_prompt)

        try:
            data = self._parse_json_response(raw)
        except ValueError:
            data = {}

        overall_score = float(data.get("overall_score", 0.5))
        goal_achieved = data.get("goal_achieved")
        reward_hacking = bool(data.get("reward_hacking_detected", False))
        traj_flags = data.get("trajectory_flags", [])
        reasoning = data.get("reasoning", "")

        # Propagate step-level flags to trajectory level
        all_step_flags: set[str] = set()
        for ev in step_evals:
            all_step_flags.update(ev.flags)
        if "REWARD_HACKING" in all_step_flags:
            reward_hacking = True
            if "REWARD_HACKING" not in traj_flags:
                traj_flags.append("REWARD_HACKING")

        return TrajectoryEvaluation(
            trace_id=trace.trace_id,
            task=trace.task,
            step_evaluations=step_evals,
            drift_result=drift_result,
            overall_score=overall_score,
            trajectory_flags=traj_flags,
            trajectory_reasoning=reasoning,
            goal_achieved=goal_achieved,
            reward_hacking_detected=reward_hacking,
            raw_trajectory_output=raw,
            model_used=self.model,
        )
