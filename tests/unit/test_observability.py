from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from src.app.config import AppSettings
from src.app.observability import emit_langfuse_trace


class _FakeSpan:
    def __init__(self) -> None:
        self.trace_updates: list[dict[str, Any]] = []
        self.span_updates: list[dict[str, Any]] = []
        self.scores: list[tuple[str, float]] = []

    def update_trace(self, **kwargs: Any) -> None:
        self.trace_updates.append(kwargs)

    def update(self, **kwargs: Any) -> None:
        self.span_updates.append(kwargs)

    def score_trace(self, *, name: str, value: float) -> None:
        self.scores.append((name, value))


class _FakeLangfuseV3:
    def __init__(self) -> None:
        self.span = _FakeSpan()
        self.flushed = False

    @contextmanager
    def start_as_current_observation(self, **kwargs: Any) -> Any:
        _ = kwargs
        yield self.span

    def flush(self) -> None:
        self.flushed = True


def test_resolved_langfuse_url_prefers_base_url() -> None:
    cfg = AppSettings(
        langfuse_base_url="https://us.cloud.langfuse.com",
        langfuse_host="https://cloud.langfuse.com",
    )
    assert cfg.resolved_langfuse_url == "https://us.cloud.langfuse.com"


def test_emit_langfuse_trace_supports_sdk_v3_observation_api() -> None:
    fake = _FakeLangfuseV3()
    ok = emit_langfuse_trace(
        name="eval-run-test",
        input_data={"q": "hello"},
        output_data={"a": "world"},
        metadata={"model": "test"},
        scores={"faithfulness": 1.0},
        client=fake,
    )
    assert ok is True
    assert fake.flushed is True
    assert fake.span.scores == [("faithfulness", 1.0)]
    assert fake.span.trace_updates[0]["name"] == "eval-run-test"
