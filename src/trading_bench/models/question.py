from enum import Enum
from pydantic import BaseModel, Field


class Category(str, Enum):
    TECHNICAL_ANALYSIS = "technical_analysis"
    FUNDAMENTAL_ANALYSIS = "fundamental_analysis"
    NEWS_SENTIMENT = "news_sentiment"
    FINANCIAL_REASONING = "financial_reasoning"
    STOCK_SCREENING = "stock_screening"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvalMethod(str, Enum):
    GROUND_TRUTH = "ground_truth"
    LLM_JUDGE = "llm_judge"
    BACKTEST = "backtest"


class RubricItem(BaseModel):
    criterion: str
    weight: float = Field(ge=0.0, le=1.0)


class QuestionMetadata(BaseModel):
    ticker: str | None = None
    date_range: str | None = None
    data_source: str | None = None
    actual_direction: str | None = None
    actual_return: float | None = None


class Question(BaseModel):
    id: str
    category: Category
    difficulty: Difficulty
    question: str
    context: str = ""
    expected_answer: str | None = None
    rubric: list[RubricItem] = Field(default_factory=list)
    eval_method: EvalMethod
    metadata: QuestionMetadata = Field(default_factory=QuestionMetadata)
