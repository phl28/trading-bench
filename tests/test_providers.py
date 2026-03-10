from trading_bench.providers.registry import SUPPORTED_MODELS, get_provider_for_model


def test_supported_models_not_empty():
    assert len(SUPPORTED_MODELS) > 0


def test_all_models_have_fields():
    for m in SUPPORTED_MODELS:
        assert m.model_id
        assert m.display_name
        assert m.provider


def test_get_provider_for_known_model():
    assert get_provider_for_model("gpt-4.1") == "openai"
    assert get_provider_for_model("anthropic/claude-sonnet-4-6") == "anthropic"
    assert get_provider_for_model("deepseek/deepseek-chat") == "deepseek"


def test_get_provider_for_unknown_model():
    assert get_provider_for_model("unknown/model") == "unknown"


def test_unique_model_ids():
    ids = [m.model_id for m in SUPPORTED_MODELS]
    assert len(ids) == len(set(ids))
