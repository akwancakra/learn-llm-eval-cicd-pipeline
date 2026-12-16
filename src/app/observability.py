from __future__ import annotations

import inspect
import logging
from typing import Any

from src.app.config import app_settings

logger = logging.getLogger(__name__)
_client_cache: Any = None


def get_langfuse_client() -> Any | None:
    """Create or reuse a Langfuse client compatible with SDK v2, v3, v4, and v5."""
    global _client_cache
    if not app_settings.langfuse_enabled:
        return None
    if _client_cache is not None:
        return _client_cache

    try:
        from langfuse import Langfuse

        url = app_settings.resolved_langfuse_url
        params = inspect.signature(Langfuse.__init__).parameters
        kwargs: dict[str, Any] = {
            "public_key": app_settings.langfuse_public_key or None,
            "secret_key": app_settings.langfuse_secret_key or None,
        }
        if "base_url" in params:
            kwargs["base_url"] = url
        else:
            kwargs["host"] = url

        _client_cache = Langfuse(**kwargs)
        return _client_cache
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to initialize Langfuse client: %s", exc)
        return None


def emit_langfuse_trace(
    *,
    name: str,
    input_data: Any,
    output_data: Any,
    metadata: dict[str, Any] | None = None,
    scores: dict[str, float] | None = None,
    trace_id: str | None = None,
    client: Any | None = None,
) -> bool:
    """Emit a trace + scores to Langfuse across SDK v2 (trace) and v3+ (OTel spans)."""
    lf_client = client if client is not None else get_langfuse_client()
    if lf_client is None:
        return False

    meta = metadata or {}
    score_map = scores or {}

    try:
        # Langfuse SDK v3/v4/v5 OpenTelemetry-based API
        if hasattr(lf_client, "start_as_current_span"):
            with lf_client.start_as_current_span(
                name=name,
                input=input_data,
                metadata=meta,
            ) as span:
                if hasattr(span, "update_trace"):
                    span.update_trace(
                        name=name,
                        input=input_data,
                        output=output_data,
                        metadata=meta,
                    )
                if hasattr(span, "update"):
                    span.update(output=output_data)
                for score_name, score_val in score_map.items():
                    if hasattr(span, "score_trace"):
                        span.score_trace(name=score_name, value=float(score_val))
                    elif hasattr(lf_client, "score_current_trace"):
                        lf_client.score_current_trace(name=score_name, value=float(score_val))
            if hasattr(lf_client, "flush"):
                lf_client.flush()
            return True

        if hasattr(lf_client, "start_as_current_observation"):
            with lf_client.start_as_current_observation(
                as_type="span",
                name=name,
                input=input_data,
                metadata=meta,
            ) as obs:
                if hasattr(obs, "update_trace"):
                    obs.update_trace(
                        name=name,
                        input=input_data,
                        output=output_data,
                        metadata=meta,
                    )
                if hasattr(obs, "update"):
                    obs.update(output=output_data)
                for score_name, score_val in score_map.items():
                    if hasattr(obs, "score_trace"):
                        obs.score_trace(name=score_name, value=float(score_val))
            if hasattr(lf_client, "flush"):
                lf_client.flush()
            return True

        # Legacy Langfuse SDK v2 fallback
        if hasattr(lf_client, "trace"):
            trace_kwargs: dict[str, Any] = {
                "name": name,
                "input": input_data,
                "output": output_data,
                "metadata": meta,
            }
            if trace_id:
                trace_kwargs["id"] = trace_id
            trace = lf_client.trace(**trace_kwargs)
            for score_name, score_val in score_map.items():
                trace.score(name=score_name, value=float(score_val))
            if hasattr(lf_client, "flush"):
                lf_client.flush()
            return True

        logger.warning("Unsupported Langfuse client API; trace '%s' was not emitted.", name)
        return False
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to emit Langfuse trace '%s': %s", name, exc)
        return False
