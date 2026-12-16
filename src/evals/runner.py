from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

from src.app.assistant import SupportAssistant
from src.app.config import app_settings
from src.app.observability import emit_langfuse_trace
from src.evals.evaluators import aevaluate_case


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(round((pct / 100.0) * (len(ordered) - 1)), len(ordered) - 1)
    return ordered[idx]


def _log_run_to_langfuse(run_name: str, summary: dict[str, Any], enabled: bool = True) -> None:
    if not enabled:
        return
    score_keys = (
        "schema_valid_rate",
        "citation_presence_rate",
        "abstention_accuracy",
        "faithfulness",
        "answer_relevance",
    )
    scores = {k: float(summary[k]) for k in score_keys if k in summary}
    emit_langfuse_trace(
        name=f"eval-run-{run_name}",
        input_data={"run_name": run_name, "execution_mode": summary.get("execution_mode")},
        output_data=summary,
        metadata={
            "llm_provider": app_settings.llm_provider,
            "llm_model": app_settings.llm_model,
            "judge_model": app_settings.judge_model,
            "total_cases": summary.get("total_cases"),
        },
        scores=scores,
    )


async def arun_evaluation(
    dataset_path: Path,
    max_concurrency: int = 5,
    run_name: str | None = None,
    execution_mode: str | None = None,
    enable_langfuse: bool | None = None,
) -> dict[str, Any]:
    resolved_mode = execution_mode or app_settings.eval_execution_mode
    resolved_langfuse = (
        app_settings.langfuse_enabled if enable_langfuse is None else enable_langfuse
    )
    assistant = SupportAssistant(
        execution_mode=resolved_mode,
        enable_langfuse=resolved_langfuse,
    )
    cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    semaphore = asyncio.Semaphore(max(max_concurrency, 1))
    use_judge = resolved_mode == "live"

    async def _eval_one(case: dict[str, Any]) -> dict[str, float]:
        async with semaphore:
            answer = await assistant.aanswer(case["question"])
            return await aevaluate_case(case, answer, use_llm_judge=use_judge)

    item_scores = list(await asyncio.gather(*(_eval_one(case) for case in cases)))

    n = max(len(item_scores), 1)
    resolved_run: str = run_name or os.getenv("GITHUB_RUN_ID") or "local"
    summary: dict[str, Any] = {
        "run_name": resolved_run,
        "execution_mode": resolved_mode,
        "total_cases": len(cases),
        "schema_valid_rate": round(sum(s["schema_valid"] for s in item_scores) / n, 4),
        "citation_presence_rate": round(sum(s["citation_ok"] for s in item_scores) / n, 4),
        "abstention_accuracy": round(sum(s["abstention_ok"] for s in item_scores) / n, 4),
        "faithfulness": round(sum(s["faithfulness"] for s in item_scores) / n, 4),
        "answer_relevance": round(sum(s["answer_relevance"] for s in item_scores) / n, 4),
        "p95_latency_ms": round(percentile([s["latency_ms"] for s in item_scores], 95.0), 2),
        "avg_cost_per_query_usd": round(sum(s["cost_usd"] for s in item_scores) / n, 6),
    }
    _log_run_to_langfuse(resolved_run, summary, enabled=resolved_langfuse)
    return summary


def run_evaluation(
    dataset_path: Path,
    execution_mode: str | None = None,
    enable_langfuse: bool | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        arun_evaluation(
            dataset_path,
            execution_mode=execution_mode,
            enable_langfuse=enable_langfuse,
        )
    )


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        "## Automated LLM Evaluation Report",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for key, val in summary.items():
        lines.append(f"| `{key}` | `{val}` |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run golden dataset LLM evaluation.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--report", default="eval_report.md")
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    summary = asyncio.run(
        arun_evaluation(
            Path(args.dataset),
            max_concurrency=args.concurrency,
            run_name=args.run_name,
        )
    )
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(args.report).write_text(render_markdown_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
