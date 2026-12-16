from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

KNOWN_MODEL_PREFIXES = ("google-gla:", "openai:", "deepseek:", "ollama:", "anthropic:")


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["gemini", "openai", "deepseek", "ollama"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-pro"
    eval_execution_mode: Literal["mock", "live"] = "mock"
    prompt_path: str = "prompts/support_assistant.yaml"
    knowledge_base_dir: str = "datasets/knowledge_base"

    gemini_api_key: str = ""
    openai_api_key: str = ""
    openai_base_url: str | None = None
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    ollama_base_url: str = "http://localhost:11434/v1"

    langfuse_enabled: bool = False
    langfuse_base_url: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    @property
    def resolved_langfuse_url(self) -> str:
        return self.langfuse_base_url or self.langfuse_host or "https://cloud.langfuse.com"


def resolve_pydantic_ai_model(provider: str, model: str) -> str:
    """Map provider + model name into a Pydantic AI model identifier string."""
    if model.startswith(KNOWN_MODEL_PREFIXES):
        return model
    prefix_map = {
        "gemini": "google-gla",
        "openai": "openai",
        "deepseek": "deepseek",
        "ollama": "ollama",
    }
    prefix = prefix_map.get(provider.lower(), "openai")
    return f"{prefix}:{model}"


def _build_openai_compatible_model(
    model_name: str,
    *,
    base_url: str | None,
    api_key: str | None,
) -> Any:
    """Build a Pydantic AI OpenAI-compatible model with optional custom base_url."""
    import pydantic_ai.models.openai as openai_models
    from pydantic_ai.providers.openai import OpenAIProvider

    model_cls: Any = getattr(openai_models, "OpenAIChatModel", None) or getattr(
        openai_models, "OpenAIModel", None
    )
    if model_cls is None:
        raise RuntimeError("No OpenAI chat model class found in pydantic_ai.models.openai")

    provider_kwargs: dict[str, Any] = {}
    if base_url:
        provider_kwargs["base_url"] = base_url
    if api_key:
        provider_kwargs["api_key"] = api_key
    return model_cls(model_name, provider=OpenAIProvider(**provider_kwargs))


def build_pydantic_ai_model(
    provider: str,
    model: str,
    settings: AppSettings | None = None,
) -> Any:
    """Construct a Pydantic AI model supporting custom OpenAI-compatible base URLs."""
    cfg = settings or app_settings
    normalized = provider.lower()
    clean_model = model.split(":", 1)[1] if model.startswith(f"{normalized}:") else model

    if normalized == "openai":
        if cfg.openai_base_url or cfg.openai_api_key:
            return _build_openai_compatible_model(
                clean_model,
                base_url=cfg.openai_base_url,
                api_key=cfg.openai_api_key or "not-needed",
            )
        return resolve_pydantic_ai_model(normalized, clean_model)

    if normalized == "deepseek":
        return _build_openai_compatible_model(
            clean_model,
            base_url=cfg.deepseek_base_url,
            api_key=cfg.deepseek_api_key or None,
        )

    if normalized == "ollama":
        return _build_openai_compatible_model(
            clean_model,
            base_url=cfg.ollama_base_url,
            api_key=cfg.openai_api_key or "ollama",
        )

    if normalized == "gemini" and cfg.gemini_api_key and not os.getenv("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = cfg.gemini_api_key

    return resolve_pydantic_ai_model(normalized, model)


def load_prompt_config(path: str | Path) -> dict[str, Any]:
    """Load and validate externalized YAML prompt configuration."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError("Prompt YAML must deserialize into a mapping.")
    return data


app_settings = AppSettings()
