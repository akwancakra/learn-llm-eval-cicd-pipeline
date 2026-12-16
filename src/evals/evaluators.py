from __future__ import annotations

from typing import Any

from src.app.config import app_settings, build_pydantic_ai_model
from src.app.schemas import JudgeScore, SupportAnswer


async def _run_llm_judge(
    question: str, expected_facts: list[str], result: SupportAnswer
) -> JudgeScore | None:
    """Run LLM-as-a-Judge scoring in live mode; returns None on error."""
    try:
        from pydantic_ai import Agent

        model = build_pydantic_ai_model(app_settings.llm_provider, app_settings.judge_model)
        agent = Agent(
            model=model,
            output_type=JudgeScore,
            system_prompt=(
                "You are a strict LLM evaluation judge. Score faithfulness (0.0-1.0) based on whether "
                "all claims in the answer align with expected facts, and answer_relevance (0.0-1.0) "
                "based on whether the answer directly addresses the question."
            ),
        )
        prompt = (
            f"Question: {question}\n"
            f"Expected Facts: {expected_facts}\n"
            f"Model Answer: {result.answer}\n"
            f"Model Grounded Flag: {result.grounded}\n"
            f"Citations: {result.cited_doc_ids}"
        )
        res = await agent.run(prompt)
        return res.output
    except Exception:  # noqa: BLE001
        return None


def evaluate_case(case: dict[str, Any], result: SupportAnswer) -> dict[str, float]:
    """Deterministic evaluation scorer for a single golden dataset case."""
    expected_grounded = bool(case["expected_grounded"])
    expected_facts: list[str] = list(case.get("expected_facts", []))
    expected_doc_id = case.get("expected_doc_id")

    schema_valid = 1.0
    abstention_ok = 1.0 if (result.grounded == expected_grounded) else 0.0

    if expected_grounded:
        citation_ok = (
            1.0 if (expected_doc_id and expected_doc_id in result.cited_doc_ids) else 0.0
        )
        matched_facts = sum(
            1 for fact in expected_facts if fact.lower() in result.answer.lower()
        )
        fact_ratio = matched_facts / max(len(expected_facts), 1)
        faithfulness = 1.0 if (result.grounded and fact_ratio >= 1.0) else fact_ratio
        relevance = 1.0 if fact_ratio > 0 else 0.0
    else:
        citation_ok = 1.0
        faithfulness = 1.0 if not result.grounded else 0.0
        relevance = 1.0 if not result.grounded else 0.0

    return {
        "schema_valid": schema_valid,
        "citation_ok": citation_ok,
        "abstention_ok": abstention_ok,
        "faithfulness": faithfulness,
        "answer_relevance": relevance,
        "latency_ms": result.latency_ms,
        "cost_usd": result.estimated_cost_usd,
    }


async def aevaluate_case(
    case: dict[str, Any],
    result: SupportAnswer,
    use_llm_judge: bool = False,
) -> dict[str, float]:
    """Evaluate a case using deterministic checks and optional LLM-as-a-Judge."""
    scores = evaluate_case(case, result)
    if use_llm_judge and bool(case.get("expected_grounded", False)):
        verdict = await _run_llm_judge(
            question=str(case["question"]),
            expected_facts=list(case.get("expected_facts", [])),
            result=result,
        )
        if verdict is not None:
            scores["faithfulness"] = round(verdict.faithfulness, 4)
            scores["answer_relevance"] = round(verdict.answer_relevance, 4)
    return scores
