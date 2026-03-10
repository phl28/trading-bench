from trading_bench.models.question import Category, Question
from trading_bench.models.evaluation import Evaluation
from trading_bench.models.leaderboard import CategoryScore


class ScoreAggregator:
    @staticmethod
    def aggregate_by_category(
        evaluations: list[Evaluation],
        questions: list[Question],
    ) -> list[CategoryScore]:
        q_map = {q.id: q for q in questions}
        by_cat: dict[Category, list[float]] = {}

        for ev in evaluations:
            q = q_map.get(ev.question_id)
            if q is None:
                continue
            by_cat.setdefault(q.category, []).append(ev.overall_score)

        return [
            CategoryScore(
                category=cat,
                score=sum(scores) / len(scores) if scores else 0.0,
                num_questions=len(scores),
            )
            for cat, scores in sorted(by_cat.items(), key=lambda x: x[0].value)
        ]

    @staticmethod
    def overall_score(category_scores: list[CategoryScore]) -> float:
        if not category_scores:
            return 0.0
        return sum(cs.score for cs in category_scores) / len(category_scores)
