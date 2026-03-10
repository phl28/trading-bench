from typing import Protocol
from trading_bench.models.answer import LLMAnswer


class LLMProvider(Protocol):
    async def complete(
        self,
        model: str,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMAnswer: ...
