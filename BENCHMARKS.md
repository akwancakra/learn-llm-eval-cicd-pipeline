# Model Evaluation Benchmarks & Quality Gate Log

This document records real evaluation runs against `datasets/golden_smoke.jsonl` (15 cases covering factual retrieval, multi-hop questions, unanswerable queries, and prompt-injection defense) and documents how the fail-closed CI quality gate behaves on **Accuracy vs. Latency vs. Cost** trade-offs.

---

## Experiment Summary

| Run ID | Date (UTC) | Provider / Endpoint | Model | Schema Valid | Citation Rate | Abstention Acc. | Faithfulness | Relevance | P95 Latency | Avg Cost / Query | Quality Gate |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `local` | 2026-12-16 | Local Deterministic Mock | `mock` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.30 ms | $0.000627 | **PASS** |
| `local-live-01` | 2026-12-16 | OpenRouter (OpenAI-compatible) | `nvidia/nemotron-3-ultra-550b-a55b:free` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 21,211.04 ms | $0.000627* | **FAIL** (`p95_latency_ms > 4000 ms`) |

> *Estimated cost column uses the configured fallback estimate when the provider endpoint does not return token billing metadata; `:free` tier endpoints incur $0 direct API billing.*

---

## Key Engineering Finding: Why `local-live-01` Failed the Quality Gate

In `local-live-01`, `nvidia/nemotron-3-ultra-550b-a55b:free` achieved **100% across every quality and safety metric**:
* Strict Pydantic structured output (`schema_valid_rate = 1.0`)
* Exact document citations (`citation_presence_rate = 1.0`)
* Prompt-injection & unanswerable abstention (`abstention_accuracy = 1.0`)
* Semantic faithfulness and relevance (`1.0 / 1.0`)

However, the **Quality Gate intentionally blocked the run (`exit code 1`)** because `p95_latency_ms` reached **21.21 seconds**, exceeding the interactive support SLA ceiling of **4.0 seconds (`4000 ms`)** defined in `eval_config/thresholds.yaml`.

### Root Cause
1. **Model Size & Free-Tier Queueing:** A 550B parameter model on a shared free-tier endpoint introduces high time-to-first-token (TTFT) and queueing delay under `concurrency=5`.
2. **Production Trade-off Demonstrated:** Accuracy alone is insufficient for production readiness. Automated LLMOps gates must enforce operational SLAs (latency and token budget) alongside semantic quality.

### Next Experiments to Record
- [ ] Run a smaller, low-latency model (e.g., 8B–70B fast endpoint or Gemini Flash) with `concurrency=3` to verify `p95_latency_ms <= 4000 ms` while maintaining `>= 0.90` quality scores.
- [ ] Record PR #1 (intentional bad prompt -> blocked on `faithfulness` / `abstention_accuracy`) and PR #2 (optimized prompt -> passed and promoted to GHCR).
