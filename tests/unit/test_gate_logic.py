from src.evals.gate import check_quality_gate


def test_quality_gate_fails_on_low_faithfulness() -> None:
    results = {
        "schema_valid_rate": 1.0,
        "citation_presence_rate": 1.0,
        "abstention_accuracy": 1.0,
        "faithfulness": 0.72,
        "answer_relevance": 0.90,
        "p95_latency_ms": 500.0,
        "avg_cost_per_query_usd": 0.001,
    }
    thresholds = {
        "minimums": {"faithfulness": 0.85},
        "maximums": {"p95_latency_ms": 4000.0},
    }
    passed, failures = check_quality_gate(results, thresholds)
    assert passed is False
    assert any("faithfulness" in f for f in failures)


def test_quality_gate_fails_on_baseline_regression() -> None:
    baseline = {"faithfulness": 0.96}
    results = {"faithfulness": 0.88, "p95_latency_ms": 300.0}
    thresholds = {
        "minimums": {"faithfulness": 0.85},
        "maximums": {"p95_latency_ms": 4000.0, "max_regression_drop": 0.05},
    }
    passed, failures = check_quality_gate(results, thresholds, baseline=baseline)
    assert passed is False
    assert any("regression" in f for f in failures)
