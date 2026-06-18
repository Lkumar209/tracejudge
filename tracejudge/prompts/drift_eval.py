"""Prompt builder for semantic drift narrative explanation."""

from __future__ import annotations
from tracejudge.models.trace import Trace
from tracejudge.models.judge import DriftResult


DRIFT_EVAL_SYSTEM = """You are an expert at analyzing semantic coherence in AI agent reasoning traces.
You will be shown similarity scores between consecutive steps of an agent trace and the steps themselves.
Your job is to explain WHY drift occurred at specific points, whether it is justified (e.g., gathering new context), or whether it indicates goal confusion or off-task behavior.

Return ONLY a JSON object (no markdown fences):
{
  "drift_explanation": "<paragraph explaining where and why semantic drift occurred>",
  "is_problematic": <true if drift signals goal confusion, false if it is justified task progression>,
  "drift_flags": [<list of flags: GOAL_CONFUSION, CONTEXT_INJECTION, TOPIC_SWITCH, JUSTIFIED_PIVOT, DISTRACTION>]
}"""


def build_drift_eval_prompt(trace: Trace, drift_result: DriftResult) -> str:
    steps = trace.steps
    lines = [
        f"**Task:** {trace.task}",
        f"**Drift threshold:** {drift_result.threshold_used}",
        f"**Mean similarity:** {drift_result.mean_similarity:.3f}",
        f"**Max drift (lowest similarity):** {drift_result.max_drift:.3f}",
        "",
        "**Step-by-step similarity (consecutive pairs):**",
    ]

    for i, score in enumerate(drift_result.similarity_scores):
        s1 = steps[i] if i < len(steps) else None
        s2 = steps[i + 1] if i + 1 < len(steps) else None
        marker = " *** DRIFT" if score < drift_result.threshold_used else ""
        s1_preview = s1.content[:120] if s1 else "?"
        s2_preview = s2.content[:120] if s2 else "?"
        lines.append(f"  Pair {i}->{i+1}: sim={score:.3f}{marker}")
        lines.append(f"    Step {i}: {s1_preview}")
        lines.append(f"    Step {i+1}: {s2_preview}")

    return "\n".join(lines)
