from pydantic import BaseModel, Field
from trading_bench.models.question import Category


class CategoryScore(BaseModel):
    category: Category
    score: float = Field(ge=0.0, le=1.0)
    num_questions: int = 0


class LeaderboardEntry(BaseModel):
    model: str
    overall_score: float = Field(ge=0.0, le=1.0)
    category_scores: list[CategoryScore] = Field(default_factory=list)
    avg_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    num_questions: int = 0


class Leaderboard(BaseModel):
    run_id: str
    entries: list[LeaderboardEntry] = Field(default_factory=list)

    @property
    def ranked(self) -> list[LeaderboardEntry]:
        return sorted(self.entries, key=lambda e: e.overall_score, reverse=True)
