import asyncio
import json
import uuid
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from trading_bench.config import DEFAULT_CONCURRENCY, DEFAULT_JUDGE_MODEL, RESULTS_DIR
from trading_bench.models.question import Category
from trading_bench.datasets.loader import load_all_datasets, validate_dataset, CATEGORY_FILES
from trading_bench.providers.registry import SUPPORTED_MODELS

console = Console()


def parse_categories(value: str) -> list[Category]:
    if value == "all":
        return list(Category)
    return [Category(c.strip()) for c in value.split(",")]


def parse_models(value: str) -> list[str]:
    return [m.strip() for m in value.split(",")]


@click.group()
def cli():
    """Trading Bench — Finance/Trading LLM Benchmark"""
    pass


@cli.command()
@click.option("--headless", is_flag=True, default=False, help="Run in headless mode (no TUI)")
@click.option("--models", "-m", required=True, help="Comma-separated model IDs")
@click.option("--categories", "-c", default="all", help="Comma-separated categories or 'all'")
@click.option("--sample", "-s", type=int, default=0, help="Sample N questions per category (0=all)")
@click.option("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Max concurrent requests")
@click.option("--judge-model", default=DEFAULT_JUDGE_MODEL, help="Model for LLM-as-judge evaluation")
def run(headless: bool, models: str, categories: str, sample: int, concurrency: int, judge_model: str):
    """Run benchmark evaluation."""
    model_list = parse_models(models)
    category_list = parse_categories(categories)
    run_id = str(uuid.uuid4())[:8]

    console.print(f"[bold]Run ID:[/bold] {run_id}")
    console.print(f"[bold]Models:[/bold] {', '.join(model_list)}")
    console.print(f"[bold]Categories:[/bold] {', '.join(c.value for c in category_list)}")
    console.print(f"[bold]Judge:[/bold] {judge_model}")
    console.print(f"[bold]Concurrency:[/bold] {concurrency}")
    console.print()

    from trading_bench.pipeline.runner import BenchmarkRunner

    runner = BenchmarkRunner(
        models=model_list,
        categories=category_list,
        judge_model=judge_model,
        concurrency=concurrency,
        sample=sample,
        run_id=run_id,
    )
    asyncio.run(runner.run())


@cli.command()
@click.option("--run-id", required=True, help="Run ID to display results for")
@click.option("--format", "fmt", type=click.Choice(["table", "json", "markdown"]), default="table")
def results(run_id: str, fmt: str):
    """Display results for a benchmark run."""
    results_path = RESULTS_DIR / run_id / "leaderboard.json"
    if not results_path.exists():
        console.print(f"[red]No results found for run {run_id}[/red]")
        raise SystemExit(1)

    from trading_bench.models.leaderboard import Leaderboard
    from trading_bench.output.formatters import format_table, format_json, format_markdown

    data = json.loads(results_path.read_text())
    leaderboard = Leaderboard.model_validate(data)

    if fmt == "table":
        console.print(format_table(leaderboard))
    elif fmt == "json":
        console.print(format_json(leaderboard))
    elif fmt == "markdown":
        console.print(format_markdown(leaderboard))


@cli.group()
def datasets():
    """Manage benchmark datasets."""
    pass


@datasets.command(name="list")
def datasets_list():
    """List available datasets."""
    table = Table(title="Available Datasets")
    table.add_column("Category", style="cyan")
    table.add_column("File", style="green")
    table.add_column("Questions", justify="right")

    for cat, filename in CATEGORY_FILES.items():
        try:
            qs = load_all_datasets([cat])
            count = str(len(qs))
        except Exception:
            count = "0"
        table.add_row(cat.value, filename, count)

    console.print(table)


@datasets.command(name="validate")
def datasets_validate():
    """Validate all dataset JSONL files."""
    all_valid = True
    for cat in Category:
        errors = validate_dataset(cat)
        if errors:
            all_valid = False
            console.print(f"[red]✗ {cat.value}:[/red]")
            for err in errors:
                console.print(f"  {err}")
        else:
            qs = load_all_datasets([cat])
            console.print(f"[green]✓ {cat.value}[/green] — {len(qs)} questions")

    if not all_valid:
        raise SystemExit(1)


def main():
    import sys
    if len(sys.argv) == 1:
        from trading_bench.app import TradingBenchApp
        app = TradingBenchApp()
        app.run()
    else:
        cli()


if __name__ == "__main__":
    main()
