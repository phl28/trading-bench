from dataclasses import dataclass


@dataclass
class ModelInfo:
    model_id: str
    display_name: str
    provider: str


SUPPORTED_MODELS: list[ModelInfo] = [
    # OpenAI
    ModelInfo("gpt-4.1", "GPT-4.1", "openai"),
    # Anthropic
    ModelInfo("anthropic/claude-opus-4-6", "Claude Opus 4.6", "anthropic"),
    ModelInfo("anthropic/claude-sonnet-4-6", "Claude Sonnet 4.6", "anthropic"),
    ModelInfo("anthropic/claude-haiku-4-5", "Claude Haiku 4.5", "anthropic"),
    # Google
    ModelInfo("gemini/gemini-2.5-pro", "Gemini 2.5 Pro", "google"),
    ModelInfo("gemini/gemini-2.5-flash", "Gemini 2.5 Flash", "google"),
    # Meta (via OpenRouter)
    ModelInfo("openrouter/meta-llama/llama-4-maverick", "Llama 4 Maverick", "meta"),
    # DeepSeek
    ModelInfo("deepseek/deepseek-chat", "DeepSeek V3", "deepseek"),
    ModelInfo("deepseek/deepseek-reasoner", "DeepSeek R1", "deepseek"),
    # Zhipu AI
    ModelInfo("openrouter/zhipu/glm-5", "GLM-5", "zhipu"),
    # MiniMax
    ModelInfo("minimax/minimax-m1", "MiniMax M1", "minimax"),
    # Moonshot
    ModelInfo("openrouter/moonshotai/kimi-k2", "Kimi K2", "moonshot"),
]


def get_provider_for_model(model_id: str) -> str:
    for m in SUPPORTED_MODELS:
        if m.model_id == model_id:
            return m.provider
    return "unknown"
