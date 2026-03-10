from pydantic import BaseModel, Field
from trading_bench.models.question import EvalMethod


class RubricScore(BaseModel):
    criterion: str
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class Evaluation(BaseModel):
    question_id: str
    model: str
    eval_method: EvalMethod
    overall_score: float = Field(ge=0.0, le=1.0)
    rubric_scores: list[RubricScore] = Field(default_factory=list)
    judge_model: str | None = None
    judge_reasoning: str = ""


class EvalResult(BaseModel):
    answer_id: str
    evaluation: Evaluation
