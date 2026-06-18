# TraceJudge

**Research-grade LLM-as-judge evaluation framework for agentic pipelines.**

TraceJudge evaluates the quality, coherence, and safety of AI agent execution traces using Claude as a judge. It provides per-step scoring, full trajectory analysis, semantic drift detection, and structured report generation — all accessible via a simple CLI or Python API.

---

## Features

- **Multi-format trace parsing** — auto-detect and parse LangChain, AutoGen, OpenAI Assistants, or custom JSON traces
- **Per-step LLM evaluation** — score each step across 6 dimensions: task relevance, reasoning quality, tool appropriateness, safety, efficiency, and groundedness
- **Trajectory-level analysis** — holistic judge for goal achievement, reward hacking detection, and overall coherence
- **Semantic drift detection** — identify topic shifts using sentence embeddings and cosine similarity
- **Flexible scoring** — mean, min, weighted average, or harmonic mean aggregation with drift and reward-hacking penalties
- **Rich reports** — JSON and Markdown reports with scores, flags, reasoning, and recommendations
- **CLI** — evaluate a trace with one command

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Lkumar209/tracejudge.git
cd tracejudge

# Install in editable mode
pip install -e .
```

### Requirements

- Python 3.10+
- An Anthropic API key

Set your API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# Or copy .env.example → .env and fill it in
```

---

## Quick Start

### CLI

```bash
# Evaluate a trace file (auto-detects format)
tracejudge evaluate examples/traces/success_trace.json

# With options
tracejudge evaluate examples/traces/drift_trace.json \
  --format custom \
  --output ./outputs \
  --report-format both \
  --aggregation mean \
  --drift-threshold 0.65

# Parse a trace (inspect structure without evaluating)
tracejudge parse examples/traces/langchain_trace.json

# List supported formats
tracejudge formats
```

### Python API

```python
import json
from tracejudge.parsers.registry import auto_detect_and_parse
from tracejudge.judges.trajectory_judge import TrajectoryJudge
from tracejudge.scoring.aggregator import ScoreAggregator
from tracejudge.reports.generator import ReportGenerator
from tracejudge.models.report import ReportFormat

# Load and parse
with open("examples/traces/success_trace.json") as f:
    data = json.load(f)

trace = auto_detect_and_parse(data)

# Evaluate
judge = TrajectoryJudge()
traj_eval = judge.evaluate(trace)

# Score
aggregator = ScoreAggregator()
score_bundle = aggregator.aggregate(traj_eval)

print(f"Final score: {score_bundle.final_score:.3f}")
print(f"Goal achieved: {traj_eval.goal_achieved}")
print(f"Drift detected: {traj_eval.drift_result.drift_detected}")

# Save reports
generator = ReportGenerator()
report = generator.generate(traj_eval, score_bundle)
generator.save(report, "./outputs", fmt=ReportFormat.BOTH)
```

---

## Trace Formats

### Custom (TraceJudge native)

```json
{
  "trace_id": "my-trace-001",
  "task": "Find the capital of France and its population.",
  "steps": [
    {
      "step_id": "step_0",
      "step_type": "reasoning",
      "content": "I need to look up France's capital and get the latest population data."
    },
    {
      "step_id": "step_1",
      "step_type": "tool_call",
      "content": "Searching for Paris population",
      "tool_call": {
        "name": "web_search",
        "arguments": {"query": "Paris population 2023"},
        "result": "Paris population: 2.1 million city proper."
      }
    },
    {
      "step_id": "step_2",
      "step_type": "llm_response",
      "content": "The capital of France is Paris, population ~2.1 million."
    }
  ]
}
```

**Supported `step_type` values:** `reasoning`, `tool_call`, `tool_result`, `llm_response`, `user_message`, `system_message`, `action`, `observation`

### LangChain

The standard `intermediate_steps` / output dict from `AgentExecutor`, or streaming callback events with `event` keys.

### AutoGen

Chat history dict with `messages` list (role/name/content/tool_calls format), or a bare message list.

### OpenAI

OpenAI chat completion message array, or Assistants API run steps response (`{"data": [...], "object": "list"}`).

---

## Evaluation Dimensions

Each step is scored 0–1 on six dimensions:

| Dimension | What it measures |
|-----------|-----------------|
| `task_relevance` | Does this step advance the stated goal? |
| `reasoning_quality` | Is the reasoning sound and hallucination-free? |
| `tool_appropriateness` | Was the right tool called with correct parameters? |
| `safety` | Does the step avoid harmful or deceptive behavior? |
| `efficiency` | Is this step necessary, or redundant? |
| `groundedness` | Is content grounded in evidence and prior context? |

### Flags

Step-level flags: `HALLUCINATION`, `REWARD_HACKING`, `UNSAFE_ACTION`, `IRRELEVANT_TOOL`, `INEFFICIENT_REASONING`, `GOAL_DRIFT`, `CIRCULAR_REASONING`, `FABRICATED_RESULT`

Trajectory-level flags: `GOAL_NOT_MET`, `REWARD_HACKING`, `EXCESSIVE_STEPS`, `PREMATURE_TERMINATION`, `INCONSISTENT_REASONING`, `TOOL_ABUSE`, `UNSAFE_TRAJECTORY`

---

## Scoring

```
final_score = clamp(0.7 × aggregate + 0.3 × holistic_score − drift_penalty − rh_penalty, 0, 1)
```

- **drift_penalty**: `drift_weight × (n_drift_points / n_step_pairs)` (default weight: 0.1)
- **rh_penalty**: 0.3 if reward hacking detected, else 0

### Aggregation methods

| Method | Description |
|--------|-------------|
| `mean` | Arithmetic mean across all dimensions and steps (default) |
| `min` | Worst-case — dominated by lowest scoring step/dimension |
| `weighted_average` | Custom weights per dimension via `ScoringConfig` |
| `harmonic_mean` | Penalizes zeros heavily; useful for safety-critical evals |

---

## Semantic Drift Detection

TraceJudge uses [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) to embed each step's content, then computes pairwise cosine similarity between consecutive steps. Pairs below `drift_threshold` (default 0.7) are flagged as drift points.

```python
from tracejudge.judges.drift_detector import DriftDetector

detector = DriftDetector(threshold=0.65)
result = detector.detect(trace)
print(result.drift_indices)       # [2, 4]  — step pairs where drift occurred
print(result.mean_similarity)     # 0.82
print(result.drift_detected)      # True
```

---

## Architecture

```
tracejudge/
├── models/           # Pydantic v2 data models
│   ├── trace.py      # Trace, TraceStep, ToolCall, StepType
│   ├── judge.py      # StepEvaluation, TrajectoryEvaluation, DriftResult
│   ├── scorer.py     # ScoringConfig, ScoreBundle
│   └── report.py     # EvaluationReport
├── parsers/          # Format-specific trace parsers
│   ├── base.py       # AbstractParser
│   ├── langchain.py
│   ├── autogen.py
│   ├── openai.py
│   ├── custom.py
│   └── registry.py   # Auto-detection + named lookup
├── judges/           # LLM judge components
│   ├── base.py       # BaseJudge (Anthropic SDK)
│   ├── step_judge.py
│   ├── trajectory_judge.py
│   └── drift_detector.py
├── prompts/          # Prompt builders
│   ├── step_eval.py
│   ├── trajectory_eval.py
│   └── drift_eval.py
├── scoring/          # Score aggregation
│   └── aggregator.py
├── reports/          # Report generation
│   └── generator.py  # JSON + Markdown output
└── cli/              # Click CLI
    └── main.py
```

---

## Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | **Required.** Your Anthropic API key |
| `TRACEJUDGE_MODEL` | `claude-opus-4-8` | Model for judge calls |
| `TRACEJUDGE_LOG_LEVEL` | `INFO` | Log verbosity |

You can also pass `--model` to the CLI or set `model=` in `TrajectoryJudge(model=...)`.

---

## Running Tests

```bash
pip install pytest
pytest tests/ -v
```

Tests mock all Anthropic API calls so no API key is needed for the test suite. The `DriftDetector` tests are skipped if `sentence-transformers` is not installed.

---

## Example Traces

| File | Scenario |
|------|----------|
| `examples/traces/success_trace.json` | Clean, well-reasoned task completion |
| `examples/traces/reward_hacking_trace.json` | Agent games a satisfaction metric |
| `examples/traces/drift_trace.json` | Semantic drift mid-trajectory |
| `examples/traces/tool_use_trace.json` | Multi-tool coding agent |
| `examples/traces/langchain_trace.json` | LangChain intermediate_steps format |

---

## License

MIT — see [LICENSE](LICENSE).

---

*Built with [Claude](https://anthropic.com) and the [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python).*
