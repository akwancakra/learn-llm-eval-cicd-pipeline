# Model Benchmarks & Quality Gate Findings

This document records empirical evaluation runs executed against `datasets/golden_smoke.jsonl` (15 test cases covering factual retrieval, multi-hop questions, unanswerable queries, and prompt-injection attempts) and explains the **Accuracy vs. Latency vs. Cost** trade-offs enforced by the CI Quality Gate.

---

## Benchmark Results (`golden_smoke.jsonl`, 15 Cases)

| Run Name | Provider / Endpoint | Model | Schema Valid | Citation Rate | Abstention | Faithfulness | Relevance | P95 Latency (ms) | Avg Cost / Query | Gate Decision |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `local-mock-baseline` | Local Mock | Deterministic Stub | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.30 | $0.000627 | **PASS** |
| `local-live-01` | OpenRouter (`openai` compat) | `nvidia/nemotron-3-ultra-550b-a55b:free` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **21,211.04** | $0.000627 | **FAIL** (`> 4,000 ms` SLA) |

---

## Key Engineering Findings (ADR)

### 1. Why a 100% Accurate Model Was Blocked by the Quality Gate
During `local-live-01`, `nvidia/nemotron-3-ultra-550b-a55b:free` achieved **1.00 across every quality and safety metric** (schema compliance, citation grounding, prompt-injection abstention, faithfulness, and relevance). However, the CI Quality Gate **intentionally failed the run** because:

```text
QUALITY GATE FAILED:
- FAIL p95_latency_ms: actual=21211.04 > max=4000.0
```

**Root Cause:**
* A 550B-parameter model hosted on a shared free-tier endpoint introduces queuing and generation latency above 20 seconds under `concurrency=5`.
* For an interactive customer support assistant, a >20s P95 latency degrades user experience and risks upstream HTTP timeouts regardless of answer accuracy.

**Decision:**
* Keep strict latency SLAs (`p95_latency_ms <= 4000.0`) in `eval_config/thresholds.yaml` for production interactive targets.
* Use smaller, faster models (e.g., 8B–70B instruction models or Flash-tier models) for the interactive `SupportAssistant`, while reserving larger reasoning models for offline batch evaluations or as the asynchronous `LLM-as-a-Judge`.

### 2. Multi-Provider OpenAI-Compatible Abstraction
`src/app/config.py` routes `LLM_PROVIDER=openai` through `OpenAIProvider(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)`, allowing zero-code-change benchmarking across OpenAI, OpenRouter, Groq, DeepSeek, LiteLLM, vLLM, and Ollama simply by changing environment variables.
