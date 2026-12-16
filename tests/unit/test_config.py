from src.app.config import AppSettings, build_pydantic_ai_model, resolve_pydantic_ai_model


def test_resolve_model_preserves_openrouter_colon_suffix() -> None:
    resolved = resolve_pydantic_ai_model("openai", "qwen/qwen3-32b:free")
    assert resolved == "openai:qwen/qwen3-32b:free"


def test_resolve_model_preserves_known_prefix() -> None:
    resolved = resolve_pydantic_ai_model("gemini", "google-gla:gemini-2.5-flash")
    assert resolved == "google-gla:gemini-2.5-flash"


def test_build_openai_compatible_model_uses_custom_base_url() -> None:
    cfg = AppSettings(
        llm_provider="openai",
        llm_model="qwen/qwen3-32b:free",
        openai_api_key="test-key",
        openai_base_url="https://openrouter.ai/api/v1",
    )
    model = build_pydantic_ai_model("openai", "qwen/qwen3-32b:free", settings=cfg)
    assert model.model_name == "qwen/qwen3-32b:free"
