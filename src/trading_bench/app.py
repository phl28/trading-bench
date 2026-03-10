import asyncio
import uuid

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Header,
    Label,
    Log,
    Static,
    TabbedContent,
    TabPane,
)
from textual.worker import Worker

from trading_bench.config import DEFAULT_JUDGE_MODEL
from trading_bench.models.question import Category
from trading_bench.providers.registry import SUPPORTED_MODELS
from trading_bench.datasets.loader import load_all_datasets


class TradingBenchApp(App):
    CSS = """
    Screen {
        layout: vertical;
    }
    #main-container {
        height: 1fr;
    }
    #config-panel {
        width: 35;
        border-right: solid $primary;
        padding: 1;
    }
    #config-panel Label {
        margin-bottom: 1;
    }
    .section-title {
        text-style: bold;
        color: $text;
        margin-top: 1;
        margin-bottom: 1;
    }
    #run-panel {
        width: 1fr;
        padding: 1;
    }
    #run-button {
        margin-top: 1;
        width: 100%;
    }
    #results-table {
        height: 1fr;
    }
    #progress-log {
        height: 12;
        border-top: solid $primary;
    }
    #status-bar {
        dock: bottom;
        height: 1;
        background: $primary;
        color: $text;
        padding: 0 1;
    }
    .model-list {
        height: auto;
        max-height: 18;
    }
    .category-list {
        height: auto;
        max-height: 10;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("r", "run_benchmark", "Run"),
        Binding("ctrl+a", "select_all_models", "All Models"),
    ]

    TITLE = "Trading Bench"
    SUB_TITLE = "Finance/Trading LLM Benchmark"

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="main-container"):
            with Vertical(id="config-panel"):
                yield Label("Models", classes="section-title")
                with VerticalScroll(classes="model-list"):
                    for m in SUPPORTED_MODELS:
                        yield Checkbox(m.display_name, id=f"model_{m.model_id.replace('/', '_')}", value=False)
                yield Label("Categories", classes="section-title")
                with VerticalScroll(classes="category-list"):
                    for cat in Category:
                        label = cat.value.replace("_", " ").title()
                        yield Checkbox(label, id=f"cat_{cat.value}", value=True)
                yield Button("Run Benchmark", id="run-button", variant="primary")

            with Vertical(id="run-panel"):
                with TabbedContent():
                    with TabPane("Results", id="tab-results"):
                        yield DataTable(id="results-table")
                    with TabPane("History", id="tab-history"):
                        yield DataTable(id="history-table")
                yield Log(id="progress-log", highlight=True, auto_scroll=True)

        yield Static("Ready", id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#results-table", DataTable)
        table.add_columns("Rank", "Model", "Overall", "Avg Latency", "Questions")
        table.cursor_type = "row"
        table.zebra_stripes = True

        history = self.query_one("#history-table", DataTable)
        history.add_columns("Run ID", "Models", "Categories", "Date")
        history.cursor_type = "row"
        history.zebra_stripes = True

        self._load_history()

        log = self.query_one("#progress-log", Log)
        questions = load_all_datasets()
        log.write_line(f"Loaded {len(questions)} questions across {len(Category)} categories")

    def _load_history(self) -> None:
        import json
        from trading_bench.config import RESULTS_DIR

        history_table = self.query_one("#history-table", DataTable)
        if not RESULTS_DIR.exists():
            return
        for run_dir in sorted(RESULTS_DIR.iterdir(), reverse=True):
            lb_path = run_dir / "leaderboard.json"
            if lb_path.exists():
                try:
                    data = json.loads(lb_path.read_text())
                    models = ", ".join(e["model"] for e in data.get("entries", []))
                    history_table.add_row(run_dir.name, models, "all", "—")
                except Exception:
                    pass

    def _get_selected_models(self) -> list[str]:
        models = []
        for m in SUPPORTED_MODELS:
            cb_id = f"model_{m.model_id.replace('/', '_')}"
            try:
                cb = self.query_one(f"#{cb_id}", Checkbox)
                if cb.value:
                    models.append(m.model_id)
            except Exception:
                pass
        return models

    def _get_selected_categories(self) -> list[Category]:
        cats = []
        for cat in Category:
            try:
                cb = self.query_one(f"#cat_{cat.value}", Checkbox)
                if cb.value:
                    cats.append(cat)
            except Exception:
                pass
        return cats

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "run-button":
            self.action_run_benchmark()

    def action_select_all_models(self) -> None:
        for m in SUPPORTED_MODELS:
            cb_id = f"model_{m.model_id.replace('/', '_')}"
            try:
                cb = self.query_one(f"#{cb_id}", Checkbox)
                cb.value = not cb.value
            except Exception:
                pass

    def action_run_benchmark(self) -> None:
        models = self._get_selected_models()
        categories = self._get_selected_categories()

        log = self.query_one("#progress-log", Log)
        status = self.query_one("#status-bar", Static)

        if not models:
            log.write_line("[ERROR] No models selected")
            return
        if not categories:
            log.write_line("[ERROR] No categories selected")
            return

        run_id = str(uuid.uuid4())[:8]
        log.write_line(f"Starting run {run_id} with {len(models)} models, {len(categories)} categories")
        status.update(f"Running benchmark {run_id}...")

        self.run_worker(
            self._run_benchmark(run_id, models, categories),
            name=f"benchmark_{run_id}",
            exclusive=True,
        )

    async def _run_benchmark(self, run_id: str, models: list[str], categories: list[Category]) -> None:
        from trading_bench.pipeline.runner import BenchmarkRunner

        log = self.query_one("#progress-log", Log)
        status = self.query_one("#status-bar", Static)
        table = self.query_one("#results-table", DataTable)

        def on_progress(model: str, qid: str, completed: int, total: int):
            log.write_line(f"  [{completed}/{total}] {model} — {qid}")
            status.update(f"Running {run_id}: {completed}/{total}")

        runner = BenchmarkRunner(
            models=models,
            categories=categories,
            judge_model=DEFAULT_JUDGE_MODEL,
            concurrency=5,
            run_id=run_id,
            on_progress=on_progress,
        )

        try:
            await runner.run()
        except Exception as e:
            log.write_line(f"[ERROR] {e}")
            status.update(f"Run {run_id} failed")
            return

        import json
        from trading_bench.config import RESULTS_DIR
        from trading_bench.models.leaderboard import Leaderboard

        lb_path = RESULTS_DIR / run_id / "leaderboard.json"
        if lb_path.exists():
            data = json.loads(lb_path.read_text())
            lb = Leaderboard.model_validate(data)

            table.clear()
            for rank, entry in enumerate(lb.ranked, 1):
                table.add_row(
                    str(rank),
                    entry.model,
                    f"{entry.overall_score:.1%}",
                    f"{entry.avg_latency_ms:.0f}ms",
                    str(entry.num_questions),
                )

        log.write_line(f"Run {run_id} complete!")
        status.update(f"Run {run_id} complete")
        self._load_history()
