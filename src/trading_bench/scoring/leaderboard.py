from trading_bench.models.question import Question
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation
from trading_bench.models.leaderboard import Leaderboard, LeaderboardEntry
from trading_bench.scoring.aggregator import ScoreAggregator


def build_leaderboard(
    run_id: str,
    answers: list[LLMAnswer],
    evaluations: list[Evaluation],
    questions: list[Question],
) -> Leaderboard:
    models = sorted(set(a.model for a in answers))
    entries: list[LeaderboardEntry] = []

    for model in models:
        model_answers = [a for a in answers if a.model == model]
        model_evals = [e for e in evaluations if e.model == model]

        cat_scores = ScoreAggregator.aggregate_by_category(model_evals, questions)
        overall = ScoreAggregator.overall_score(cat_scores)

        avg_latency = (
            sum(a.latency_ms for a in model_answers) / len(model_answers)
            if model_answers
            else 0.0
        )

        entries.append(LeaderboardEntry(
            model=model,
            overall_score=overall,
            category_scores=cat_scores,
            avg_latency_ms=avg_latency,
            num_questions=len(model_evals),
        ))

    return Leaderboard(run_id=run_id, entries=entries)
