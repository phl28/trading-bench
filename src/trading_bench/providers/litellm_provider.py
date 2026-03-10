import time
import litellm
from trading_bench.models.answer import LLMAnswer

litellm.drop_params = True


class LiteLLMProvider:
    def __init__(self, timeout: int = 120):
        self.timeout = timeout

    async def complete(
        self,
        model: str,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> LLMAnswer:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        start = time.perf_counter()
        response = await litellm.acompletion(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=self.timeout,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        usage = response.usage or {}
        return LLMAnswer(
            question_id="",
            model=model,
            provider="litellm",
            raw_response=response.choices[0].message.content or "",
            latency_ms=latency_ms,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
