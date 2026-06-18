"""Semantic drift detection using sentence embeddings."""

from __future__ import annotations
from typing import TYPE_CHECKING

from tracejudge.models.trace import Trace
from tracejudge.models.judge import DriftResult

if TYPE_CHECKING:
    import numpy as np


_ENCODER = None
_ENCODER_MODEL = "all-MiniLM-L6-v2"


def _get_encoder():
    global _ENCODER
    if _ENCODER is None:
        from sentence_transformers import SentenceTransformer
        _ENCODER = SentenceTransformer(_ENCODER_MODEL)
    return _ENCODER


class DriftDetector:
    """Detect semantic drift between consecutive trace steps."""

    def __init__(self, threshold: float = 0.7, encoder_model: str = _ENCODER_MODEL) -> None:
        self.threshold = threshold
        self.encoder_model = encoder_model

    def detect(self, trace: Trace) -> DriftResult:
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np

        contents = [step.content for step in trace.steps]
        step_ids = [step.step_id for step in trace.steps]

        if len(contents) < 2:
            return DriftResult(
                step_ids=step_ids,
                similarity_scores=[],
                drift_detected=False,
                threshold_used=self.threshold,
            )

        encoder = _get_encoder()
        embeddings = encoder.encode(contents)

        sim_scores: list[float] = []
        for i in range(len(embeddings) - 1):
            sim = float(cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0])
            sim_scores.append(sim)

        drift_indices = [i for i, s in enumerate(sim_scores) if s < self.threshold]
        drift_detected = len(drift_indices) > 0
        max_drift = float(1.0 - max(sim_scores)) if sim_scores else 0.0
        mean_sim = float(np.mean(sim_scores)) if sim_scores else 0.0

        return DriftResult(
            step_ids=step_ids,
            similarity_scores=sim_scores,
            drift_indices=drift_indices,
            max_drift=max_drift,
            mean_similarity=mean_sim,
            drift_detected=drift_detected,
            threshold_used=self.threshold,
        )
