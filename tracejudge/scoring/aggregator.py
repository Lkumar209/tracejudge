"""Score aggregation from trajectory evaluations."""

from __future__ import annotations
import statistics

from tracejudge.models.judge import TrajectoryEvaluation, EvaluationDimension
from tracejudge.models.scorer import ScoringConfig, AggregationMethod, ScoreBundle


class ScoreAggregator:
    """Aggregate per-step dimension scores into a final score bundle."""

    def __init__(self, config: ScoringConfig | None = None) -> None:
        self.config = config or ScoringConfig()

    def aggregate(self, traj_eval: TrajectoryEvaluation) -> ScoreBundle:
        step_evals = traj_eval.step_evaluations
        if not step_evals:
            return ScoreBundle(aggregate_score=0.0, final_score=0.0)

        # Collect per-dimension scores across all steps
        dim_values: dict[str, list[float]] = {dim.value: [] for dim in EvaluationDimension}
        for ev in step_evals:
            for dim, score in ev.scores.items():
                dim_values[dim.value].append(score)

        # Aggregate each dimension
        dim_scores: dict[str, float] = {}
        for dim_name, values in dim_values.items():
            if values:
                dim_scores[dim_name] = self._apply_method(values)

        # Compute overall aggregate
        if not dim_scores:
            aggregate = traj_eval.overall_score
        elif self.config.aggregation_method == AggregationMethod.WEIGHTED_AVERAGE and self.config.dimension_weights:
            total_weight = sum(self.config.dimension_weights.get(d, 1.0) for d in dim_scores)
            aggregate = sum(
                score * self.config.dimension_weights.get(dim, 1.0) / total_weight
                for dim, score in dim_scores.items()
            )
        else:
            all_values = list(dim_scores.values())
            aggregate = self._apply_method(all_values)

        # Blend with trajectory-level overall score (gives 30% weight to holistic judge)
        blended = 0.7 * aggregate + 0.3 * traj_eval.overall_score

        # Drift penalty
        drift_penalty = 0.0
        if traj_eval.drift_result and traj_eval.drift_result.drift_detected:
            n_drifts = len(traj_eval.drift_result.drift_indices)
            n_pairs = max(1, len(traj_eval.drift_result.similarity_scores))
            drift_ratio = n_drifts / n_pairs
            drift_penalty = self.config.drift_penalty_weight * drift_ratio

        # Reward hacking penalty
        rh_penalty = self.config.reward_hacking_penalty if traj_eval.reward_hacking_detected else 0.0

        final = max(0.0, min(1.0, blended - drift_penalty - rh_penalty))

        return ScoreBundle(
            dimension_scores=dim_scores,
            aggregate_score=blended,
            drift_penalty=drift_penalty,
            final_score=final,
            metadata={
                "reward_hacking_penalty": rh_penalty,
                "step_count": len(step_evals),
                "aggregation_method": self.config.aggregation_method.value,
            },
        )

    def _apply_method(self, values: list[float]) -> float:
        method = self.config.aggregation_method
        if method == AggregationMethod.MEAN or method == AggregationMethod.WEIGHTED_AVERAGE:
            return statistics.mean(values)
        elif method == AggregationMethod.MIN:
            return min(values)
        elif method == AggregationMethod.HARMONIC_MEAN:
            if any(v == 0 for v in values):
                return 0.0
            return statistics.harmonic_mean(values)
        return statistics.mean(values)
