from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)


class SupportAnswer(BaseModel):
    answer: str
    cited_doc_ids: list[str] = Field(default_factory=list)
    grounded: bool
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    trace_id: str | None = None

    @model_validator(mode="after")
    def fail_closed_on_missing_citations(self) -> SupportAnswer:
        if self.grounded and not self.cited_doc_ids:
            self.grounded = False
        return self


class JudgeScore(BaseModel):
    """Structured LLM-as-a-Judge evaluation verdict."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)
    reasoning: str = Field(..., min_length=5)
