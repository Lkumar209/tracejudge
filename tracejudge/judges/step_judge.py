"""Per-step LLM judge."""

from __future__ import annotations

from tracejudge.judges.base import BaseJudge
from tracejudge.models.trace import Trace, TraceStep
from tracejudge.models.judge import StepEvaluation, EvaluationDimension
from tracejudge.prompts.step_eval import STEP_EVAL_SYSTEM, build_step_eval_prompt


class StepJudge(BaseJudge):
    """Evaluate individual steps within a trace."""

    def evaluate_step(
        self,
        task: str,
        step: TraceStep,
        context: list[TraceStep] | None = None,
    ) -> StepEvaluation:
        user_prompt = build_step_eval_prompt(task, step, context)
        raw = self._call_llm(STEP_EVAL_SYSTEM, user_prompt)

        try:
            data = self._parse_json_response(raw)
        except ValueError:
            return StepEvaluation(
                step_id=step.step_id,
                flags=["PARSE_ERROR"],
                reasoning="Failed to parse judge response.",
                raw_judge_output=raw,
                model_used=self.model,
            )

        raw_scores = data.get("scores", {})
        scores: dict[EvaluationDimension, float] = {}
        for dim in EvaluationDimension:
            val = raw_scores.get(dim.value, 0.5)
            scores[dim] = float(max(0.0, min(1.0, val)))

        return StepEvaluation(
            step_id=step.step_id,
            scores=scores,
            flags=data.get("flags", []),
            reasoning=data.get("reasoning", ""),
            raw_judge_output=raw,
            model_used=self.model,
        )

    def evaluate_trace_steps(self, trace: Trace) -> list[StepEvaluation]:
        evaluations: list[StepEvaluation] = []
        for i, step in enumerate(trace.steps):
            context = trace.steps[:i] if i > 0 else None
            ev = self.evaluate_step(trace.task, step, context)
            evaluations.append(ev)
        return evaluations
