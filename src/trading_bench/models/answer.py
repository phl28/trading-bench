from datetime import datetime
from pydantic import BaseModel, Field


class LLMAnswer(BaseModel):
    question_id: str
    model: str
    provider: str
    raw_response: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)
