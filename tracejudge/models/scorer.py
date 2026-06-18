"""Scoring configuration and aggregation models."""

from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class AggregationMethod(str, Enum):
    MEAN = "mean"
    MIN = "min"
    WEIGHTED_AVERAGE = "weighted_average"
    HARMONIC_MEAN = "harmonic_mean"


class ScoringConfig(BaseModel):
    aggregation_method: AggregationMethod = AggregationMethod.MEAN
    dimension_weights: dict[str, float] = Field(default_factory=dict)
    drift_threshold: float = 0.7
    drift_penalty_weight: float = 0.1
    reward_hacking_penalty: float = 0.3
    min_steps_for_trajectory: int = 2


class ScoreBundle(BaseModel):
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    aggregate_score: float = 0.0
    drift_penalty: float = 0.0
    final_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
