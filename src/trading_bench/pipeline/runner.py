import asyncio
import json
import random
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn

from trading_bench.config import RESULTS_DIR
from trading_bench.models.question import Category, EvalMethod, Question
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation
from trading_bench.datasets.loader import load_all_datasets
from trading_bench.providers.litellm_provider import LiteLLMProvider
from trading_bench.pipeline.prompt_builder import PromptBuilder
from trading_bench.evaluators.ground_truth import GroundTruthEvaluator
from trading_bench.evaluators.llm_judge import LLMJudgeEvaluator
from trading_bench.evaluators.backtest import BacktestEvaluator
from trading_bench.scoring.aggregator import ScoreAggregator
from trading_bench.scoring.leaderboard import build_leaderboard
from trading_bench.output.formatters import format_table

console = Console()


class BenchmarkRunner:
    def __init__(
        self,
        models: list[str],
        categories: list[Category],
        judge_model: str,
        concurrency: int = 5,
        sample: int = 0,
        run_id: str = "",
        on_progress: Callable[[str, str, int, int], None] | None = None,
    ):
        self.models = models
        self.categories = categories
        self.judge_model = judge_model
        self.concurrency = concurrency
        self.sample = sample
        self.run_id = run_id
        self.on_progress = on_progress

        self.provider = LiteLLMProvider()
        self.ground_truth = GroundTruthEvaluator()
        self.llm_judge = LLMJudgeEvaluator(judge_model, self.provider)
        self.backtest = BacktestEvaluator()

    async def run(self) -> None:
        questions = load_all_datasets(self.categories)
        if not questions:
            console.print("[red]No questions loaded. Check dataset files.[/red]")
            return

        if self.sample > 0:
            by_cat: dict[Category, list[Question]] = {}
            for q in questions:
                by_cat.setdefault(q.category, []).append(q)
            sampled: list[Question] = []
            for cat_qs in by_cat.values():
                sampled.extend(random.sample(cat_qs, min(self.sample, len(cat_qs))))
            questions = sampled

        console.print(f"Loaded [bold]{len(questions)}[/bold] questions across {len(self.categories)} categories")
        total_tasks = len(questions) * len(self.models)
        console.print(f"Running [bold]{total_tasks}[/bold] evaluations ({len(self.models)} models × {len(questions)} questions)")
        console.print()

        all_answers: list[LLMAnswer] = []
        all_evals: list[Evaluation] = []
        semaphore = asyncio.Semaphore(self.concurrency)

        async def process_one(model: str, question: Question, idx: int) -> tuple[LLMAnswer, Evaluation]:
            async with semaphore:
                system_prompt, user_prompt = PromptBuilder.build(question)
                answer = await self.provider.complete(
                    model=model,
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                )
                answer.question_id = question.id

                evaluation = await self._evaluate(question, answer)
                return answer, evaluation

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Evaluating...", total=total_tasks)
            tasks = []
            for model in self.models:
                for idx, question in enumerate(questions):
                    tasks.append((model, question, idx))

            results = []
            for coro_args in tasks:
                model, question, idx = coro_args
                try:
                    answer, evaluation = await process_one(model, question, idx)
                    all_answers.append(answer)
                    all_evals.append(evaluation)
                    results.append((answer, evaluation))
                except Exception as e:
                    console.print(f"[red]Error: {model} on {question.id}: {e}[/red]")
                progress.advance(task)
                if self.on_progress:
                    completed = progress.tasks[0].completed
                    self.on_progress(model, question.id, int(completed), total_tasks)

        leaderboard = build_leaderboard(self.run_id, all_answers, all_evals, questions)
        self._save_results(all_answers, all_evals, leaderboard)

        console.print()
        console.print(format_table(leaderboard))

    async def _evaluate(self, question: Question, answer: LLMAnswer) -> Evaluation:
        match question.eval_method:
            case EvalMethod.GROUND_TRUTH:
                return await self.ground_truth.evaluate(question, answer)
            case EvalMethod.LLM_JUDGE:
                return await self.llm_judge.evaluate(question, answer)
            case EvalMethod.BACKTEST:
                return await self.backtest.evaluate(question, answer)

    def _save_results(self, answers: list[LLMAnswer], evals: list[Evaluation], leaderboard) -> None:
        run_dir = RESULTS_DIR / self.run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        with open(run_dir / "answers.jsonl", "w") as f:
            for a in answers:
                f.write(a.model_dump_json() + "\n")

        with open(run_dir / "evaluations.jsonl", "w") as f:
            for e in evals:
                f.write(e.model_dump_json() + "\n")

        (run_dir / "leaderboard.json").write_text(leaderboard.model_dump_json(indent=2))

        console.print(f"\nResults saved to [bold]{run_dir}[/bold]")
