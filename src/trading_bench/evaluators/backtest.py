import re
from trading_bench.models.question import Question, EvalMethod
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation, RubricScore


class BacktestEvaluator:
    async def evaluate(self, question: Question, answer: LLMAnswer) -> Evaluation:
        actual_direction = (question.metadata.actual_direction or "").lower()
        if not actual_direction:
            return Evaluation(
                question_id=question.id,
                model=answer.model,
                eval_method=EvalMethod.BACKTEST,
                overall_score=0.0,
                judge_reasoning="No actual_direction in metadata for backtesting.",
            )

        predicted = self._extract_direction(answer.raw_response)
        direction_score = 1.0 if predicted == actual_direction else 0.0

        rubric_scores = [
            RubricScore(
                criterion="direction_accuracy",
                score=direction_score,
                reasoning=f"Predicted: {predicted}, Actual: {actual_direction}",
            )
        ]

        magnitude_score = self._check_magnitude(answer.raw_response, question)
        if magnitude_score is not None:
            rubric_scores.append(RubricScore(
                criterion="magnitude_accuracy",
                score=magnitude_score,
                reasoning="Magnitude comparison with actual return",
            ))

        overall = sum(rs.score for rs in rubric_scores) / len(rubric_scores)

        return Evaluation(
            question_id=question.id,
            model=answer.model,
            eval_method=EvalMethod.BACKTEST,
            overall_score=overall,
            rubric_scores=rubric_scores,
            judge_reasoning=f"Backtest: predicted={predicted}, actual={actual_direction}",
        )

    @staticmethod
    def _extract_direction(response: str) -> str:
        response_lower = response.lower()
        bullish_kw = ["bullish", "buy", "long", "upward", "increase", "rise", "up"]
        bearish_kw = ["bearish", "sell", "short", "downward", "decrease", "decline", "down"]

        bull_count = sum(1 for kw in bullish_kw if kw in response_lower)
        bear_count = sum(1 for kw in bearish_kw if kw in response_lower)

        if bull_count > bear_count:
            return "up"
        elif bear_count > bull_count:
            return "down"
        return "neutral"

    @staticmethod
    def _check_magnitude(response: str, question: Question) -> float | None:
        actual_return = question.metadata.actual_return
        if actual_return is None:
            return None

        pct_matches = re.findall(r'(-?\d+\.?\d*)%', response)
        if not pct_matches:
            return None

        predicted_pcts = [float(m) for m in pct_matches]
        closest = min(predicted_pcts, key=lambda p: abs(p - actual_return * 100))
        error = abs(closest - actual_return * 100)

        if error <= 2:
            return 1.0
        elif error <= 5:
            return 0.7
        elif error <= 10:
            return 0.4
        elif error <= 20:
            return 0.2
        return 0.0
