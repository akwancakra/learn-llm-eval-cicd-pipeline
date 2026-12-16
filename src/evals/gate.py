from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def check_quality_gate(
    results: dict[str, Any],
    thresholds: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    failures: list[str] = []

    for metric, min_val in thresholds.get("minimums", {}).items():
        actual = float(results.get(metric, 0.0))
        if actual < float(min_val):
            failures.append(f"FAIL {metric}: actual={actual} < min={min_val}")

    maximums = thresholds.get("maximums", {})
    for metric, max_val in maximums.items():
        if metric == "max_regression_drop":
            continue
        actual = float(results.get(metric, 0.0))
        if actual > float(max_val):
            failures.append(f"FAIL {metric}: actual={actual} > max={max_val}")

    if baseline is not None and "max_regression_drop" in maximums:
        max_drop = float(maximums["max_regression_drop"])
        for metric in thresholds.get("minimums", {}):
            if metric in baseline and metric in results:
                drop = float(baseline[metric]) - float(results[metric])
                if drop > max_drop:
                    failures.append(
                        f"FAIL {metric} regression: drop={drop:.4f} > max_regression_drop={max_drop}"
                    )

    return len(failures) == 0, failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Enforce fail-closed LLM evaluation quality gate.")
    parser.add_argument("--results", required=True)
    parser.add_argument("--thresholds", required=True)
    parser.add_argument("--baseline", default=None)
    args = parser.parse_args()

    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    thresholds = yaml.safe_load(Path(args.thresholds).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None

    passed, failures = check_quality_gate(results, thresholds, baseline=baseline)
    if passed:
        print("QUALITY GATE PASSED")
        sys.exit(0)

    print("QUALITY GATE FAILED:")
    for item in failures:
        print(f" - {item}")
    sys.exit(1)


if __name__ == "__main__":
    main()
