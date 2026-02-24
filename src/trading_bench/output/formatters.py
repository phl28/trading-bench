import json

from rich.table import Table

from trading_bench.models.leaderboard import Leaderboard


def format_table(leaderboard: Leaderboard) -> Table:
    table = Table(title=f"Leaderboard — Run {leaderboard.run_id}")
    table.add_column("Rank", justify="right", style="bold")
    table.add_column("Model", style="cyan")
    table.add_column("Overall", justify="right", style="green bold")

    categories = set()
    for entry in leaderboard.entries:
        for cs in entry.category_scores:
            categories.add(cs.category.value)

    for cat in sorted(categories):
        table.add_column(cat.replace("_", " ").title(), justify="right")

    table.add_column("Avg Latency", justify="right", style="yellow")
    table.add_column("Questions", justify="right")

    for rank, entry in enumerate(leaderboard.ranked, 1):
        cat_map = {cs.category.value: cs.score for cs in entry.category_scores}
        row = [
            str(rank),
            entry.model,
            f"{entry.overall_score:.1%}",
        ]
        for cat in sorted(categories):
            score = cat_map.get(cat)
            row.append(f"{score:.1%}" if score is not None else "—")
        row.append(f"{entry.avg_latency_ms:.0f}ms")
        row.append(str(entry.num_questions))
        table.add_row(*row)

    return table


def format_json(leaderboard: Leaderboard) -> str:
    return leaderboard.model_dump_json(indent=2)


def format_markdown(leaderboard: Leaderboard) -> str:
    categories = set()
    for entry in leaderboard.entries:
        for cs in entry.category_scores:
            categories.add(cs.category.value)
    sorted_cats = sorted(categories)

    headers = ["Rank", "Model", "Overall"]
    headers.extend(cat.replace("_", " ").title() for cat in sorted_cats)
    headers.extend(["Avg Latency", "Questions"])

    lines = [
        f"# Leaderboard — Run {leaderboard.run_id}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for rank, entry in enumerate(leaderboard.ranked, 1):
        cat_map = {cs.category.value: cs.score for cs in entry.category_scores}
        row = [str(rank), entry.model, f"{entry.overall_score:.1%}"]
        for cat in sorted_cats:
            score = cat_map.get(cat)
            row.append(f"{score:.1%}" if score is not None else "—")
        row.append(f"{entry.avg_latency_ms:.0f}ms")
        row.append(str(entry.num_questions))
        lines.append("| " + " | ".join(row) + " |")

    return "\n".join(lines)
