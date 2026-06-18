"""TraceJudge CLI — evaluate agentic traces from the command line."""

from __future__ import annotations
import json
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()


@click.group()
@click.version_option(version="0.1.0", prog_name="tracejudge")
def cli() -> None:
    """TraceJudge: LLM-as-judge evaluation framework for agentic pipelines."""


@cli.command("evaluate")
@click.argument("trace_file", type=click.Path(exists=True))
@click.option("--format", "-f", "fmt", default=None, help="Trace format: langchain|autogen|openai|custom (auto-detected if omitted)")
@click.option("--output", "-o", default="./outputs", help="Directory to save report files", show_default=True)
@click.option("--report-format", "-r", "report_fmt", default="both", type=click.Choice(["json", "markdown", "both"]), show_default=True)
@click.option("--model", "-m", default=None, help="Anthropic model to use (overrides TRACEJUDGE_MODEL env var)")
@click.option("--no-drift", is_flag=True, default=False, help="Skip semantic drift detection")
@click.option("--aggregation", "-a", default="mean", type=click.Choice(["mean", "min", "weighted_average", "harmonic_mean"]), show_default=True)
@click.option("--drift-threshold", default=0.7, type=float, show_default=True, help="Cosine similarity threshold for drift detection")
@click.option("--trace-id", default=None, help="Override trace ID (otherwise generated from file)")
def evaluate(
    trace_file: str,
    fmt: str | None,
    output: str,
    report_fmt: str,
    model: str | None,
    no_drift: bool,
    aggregation: str,
    drift_threshold: float,
    trace_id: str | None,
) -> None:
    """Evaluate an agent trace file and generate a judge report."""
    from tracejudge.parsers.registry import auto_detect_and_parse
    from tracejudge.judges.trajectory_judge import TrajectoryJudge
    from tracejudge.scoring.aggregator import ScoreAggregator
    from tracejudge.reports.generator import ReportGenerator
    from tracejudge.models.scorer import ScoringConfig, AggregationMethod
    from tracejudge.models.report import ReportFormat

    path = Path(trace_file)
    console.print(f"\n[bold cyan]TraceJudge[/bold cyan] evaluating [green]{path.name}[/green]...")

    # Load raw data
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            console.print(f"[red]Error:[/red] Could not parse JSON: {e}")
            sys.exit(1)

    # Parse trace
    try:
        trace = auto_detect_and_parse(data, trace_id=trace_id, format_hint=fmt)
    except Exception as e:
        console.print(f"[red]Error parsing trace:[/red] {e}")
        sys.exit(1)

    console.print(f"  Parsed [bold]{trace.num_steps}[/bold] steps from [cyan]{trace.source_format}[/cyan] format")
    console.print(f"  Task: {trace.task[:80]}...")

    # Configure scoring
    scoring_config = ScoringConfig(
        aggregation_method=AggregationMethod(aggregation),
        drift_threshold=drift_threshold,
    )

    # Run evaluation
    try:
        judge = TrajectoryJudge(
            model=model,
            scoring_config=scoring_config,
            run_drift_detection=not no_drift,
        )
        with console.status("[bold yellow]Running LLM judge evaluation...[/bold yellow]"):
            traj_eval = judge.evaluate(trace)
    except Exception as e:
        console.print(f"[red]Evaluation failed:[/red] {e}")
        sys.exit(1)

    # Aggregate scores
    aggregator = ScoreAggregator(config=scoring_config)
    score_bundle = aggregator.aggregate(traj_eval)

    # Generate report
    generator = ReportGenerator()
    report = generator.generate(traj_eval, score_bundle)
    fmt_enum = ReportFormat(report_fmt)
    saved_paths = generator.save(report, output, fmt=fmt_enum)

    # Display results
    _display_results(report, score_bundle, traj_eval)

    console.print(f"\n[bold green]Reports saved:[/bold green]")
    for p in saved_paths:
        console.print(f"  [dim]{p}[/dim]")


@cli.command("parse")
@click.argument("trace_file", type=click.Path(exists=True))
@click.option("--format", "-f", "fmt", default=None, help="Force a specific format")
@click.option("--output", "-o", default=None, help="Save parsed trace to JSON file")
def parse_trace(trace_file: str, fmt: str | None, output: str | None) -> None:
    """Parse a trace file and display its structure."""
    from tracejudge.parsers.registry import auto_detect_and_parse

    path = Path(trace_file)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    trace = auto_detect_and_parse(data, format_hint=fmt)

    table = Table(title=f"Trace: {trace.trace_id}", box=box.SIMPLE_HEAVY)
    table.add_column("Step ID", style="cyan")
    table.add_column("Type", style="yellow")
    table.add_column("Content Preview", style="white")

    for step in trace.steps:
        preview = step.content[:70].replace("\n", " ")
        table.add_row(step.step_id, step.step_type.value, preview)

    console.print(table)
    console.print(f"\nFormat: [cyan]{trace.source_format}[/cyan]  |  Steps: [bold]{trace.num_steps}[/bold]")
    console.print(f"Task: {trace.task}")

    if output:
        out = Path(output)
        out.write_text(json.dumps(trace.model_dump(mode="json"), indent=2), encoding="utf-8")
        console.print(f"\nSaved parsed trace to [green]{out}[/green]")


@cli.command("formats")
def list_formats() -> None:
    """List supported trace formats."""
    from tracejudge.parsers.registry import ParserRegistry

    console.print(Panel(
        "\n".join(f"  • [cyan]{fmt}[/cyan]" for fmt in ParserRegistry.available_formats()),
        title="Supported Trace Formats",
        border_style="blue",
    ))


def _display_results(report, score_bundle, traj_eval) -> None:
    from tracejudge.models.judge import EvaluationDimension

    score_table = Table(title="Evaluation Scores", box=box.ROUNDED)
    score_table.add_column("Dimension", style="cyan")
    score_table.add_column("Score", justify="right")
    score_table.add_column("Bar", style="green")

    for dim_name, val in score_bundle.dimension_scores.items():
        bar = "█" * int(val * 10) + "░" * (10 - int(val * 10))
        color = "green" if val >= 0.7 else ("yellow" if val >= 0.4 else "red")
        score_table.add_row(dim_name, f"[{color}]{val:.3f}[/{color}]", f"[{color}]{bar}[/{color}]")

    console.print("\n", score_table)

    final_color = "green" if score_bundle.final_score >= 0.7 else ("yellow" if score_bundle.final_score >= 0.4 else "red")
    console.print(Panel(
        f"[bold {final_color}]{score_bundle.final_score:.3f}[/bold {final_color}]\n"
        f"Aggregate: {score_bundle.aggregate_score:.3f}  |  Drift Penalty: -{score_bundle.drift_penalty:.3f}",
        title="Final Score",
        border_style=final_color,
    ))

    goal_icon = "✓" if traj_eval.goal_achieved else ("✗" if traj_eval.goal_achieved is False else "?")
    drift_icon = "⚠" if (traj_eval.drift_result and traj_eval.drift_result.drift_detected) else "✓"
    rh_icon = "⚠ REWARD HACKING" if traj_eval.reward_hacking_detected else "✓ clean"

    console.print(f"\n[bold]Status:[/bold]  Goal {goal_icon}  |  Drift {drift_icon}  |  {rh_icon}")
    if traj_eval.trajectory_flags:
        console.print(f"[bold]Flags:[/bold] [yellow]{', '.join(traj_eval.trajectory_flags)}[/yellow]")
    if traj_eval.trajectory_reasoning:
        console.print(f"\n[bold]Judge Reasoning:[/bold]\n{traj_eval.trajectory_reasoning}")
