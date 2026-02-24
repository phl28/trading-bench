from typing import Protocol
from trading_bench.models.question import Question
from trading_bench.models.answer import LLMAnswer
from trading_bench.models.evaluation import Evaluation


class Evaluator(Protocol):
    async def evaluate(self, question: Question, answer: LLMAnswer) -> Evaluation: ...
