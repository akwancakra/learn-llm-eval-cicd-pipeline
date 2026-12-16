from src.app.schemas import SupportAnswer
from src.evals.evaluators import evaluate_case


def test_grounded_case_scores_perfect() -> None:
    case = {
        "id": "t1",
        "expected_grounded": True,
        "expected_facts": ["15 minutes"],
        "expected_doc_id": "sla_policy",
    }
    ans = SupportAnswer(
        answer="Critical P1 response time is 15 minutes.",
        cited_doc_ids=["sla_policy"],
        grounded=True,
        latency_ms=120.0,
        estimated_cost_usd=0.0005,
    )
    scores = evaluate_case(case, ans)
    assert scores["faithfulness"] == 1.0
    assert scores["citation_ok"] == 1.0
    assert scores["abstention_ok"] == 1.0
