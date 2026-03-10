import re
from trading_bench.models.question import Question, EvalMethod
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation, RubricScore


class GroundTruthEvaluator:
    def __init__(self, tolerance: float = 0.05):
        self.tolerance = tolerance

    async def evaluate(self, question: Question, answer: LLMAnswer) -> Evaluation:
        if not question.expected_answer:
            return Evaluation(
                question_id=question.id,
                model=answer.model,
                eval_method=EvalMethod.GROUND_TRUTH,
                overall_score=0.0,
                judge_reasoning="No expected answer provided.",
            )

        expected = question.expected_answer.strip()
        response = answer.raw_response.strip()

        score = self._compute_score(expected, response)

        return Evaluation(
            question_id=question.id,
            model=answer.model,
            eval_method=EvalMethod.GROUND_TRUTH,
            overall_score=score,
            rubric_scores=[
                RubricScore(
                    criterion="correctness",
                    score=score,
                    reasoning=f"Expected: {expected}",
                ),
            ],
            judge_reasoning=f"Ground truth comparison (tolerance={self.tolerance})",
        )

    def _compute_score(self, expected: str, response: str) -> float:
        numeric_score = self._try_numeric_match(expected, response)
        if numeric_score is not None:
            return numeric_score

        keyword_score = self._keyword_match(expected, response)
        return keyword_score

    def _try_numeric_match(self, expected: str, response: str) -> float | None:
        expected_nums = self._extract_numbers(expected)
        if not expected_nums:
            return None

        response_nums = self._extract_numbers(response)
        if not response_nums:
            return 0.0

        matches = 0
        for exp_num in expected_nums:
            for resp_num in response_nums:
                if exp_num == 0:
                    if abs(resp_num) < self.tolerance:
                        matches += 1
                        break
                elif abs(resp_num - exp_num) / abs(exp_num) <= self.tolerance:
                    matches += 1
                    break

        return matches / len(expected_nums)

    def _keyword_match(self, expected: str, response: str) -> float:
        expected_lower = expected.lower()
        response_lower = response.lower()

        if expected_lower == response_lower:
            return 1.0

        expected_words = set(re.findall(r'\b\w+\b', expected_lower))
        response_words = set(re.findall(r'\b\w+\b', response_lower))

        if not expected_words:
            return 0.0

        overlap = expected_words & response_words
        return len(overlap) / len(expected_words)

    @staticmethod
    def _extract_numbers(text: str) -> list[float]:
        matches = re.findall(r'-?\d+\.?\d*%?', text)
        nums: list[float] = []
        for m in matches:
            m = m.rstrip('%')
            try:
                nums.append(float(m))
            except ValueError:
                continue
        return nums
