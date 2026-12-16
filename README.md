# Automated LLM Evaluation & CI/CD Pipeline (LLMOps)

An automated **LLMOps Quality Gate** built with **GitHub Actions**, **Pydantic AI**, **LangChain**, **Langfuse**, and **Docker**. Every Pull Request touching prompts, retrieval logic, or model configurations is automatically evaluated against a versioned golden dataset and blocked from merging if accuracy drops, hallucinations increase, or token cost exceeds policy thresholds.

## Architecture

```mermaid
flowchart LR
    PR[Pull Request: Prompt / Model Change] --> CI1[Stage 1: Ruff + Mypy + Mock Unit Tests]
    CI1 --> CI2[Stage 2: Async Golden Dataset Eval]
    CI2 --> LF[(Langfuse Datasets & Runs)]
    CI2 --> Gate[Stage 3: Fail-Closed Quality Gate + PR Comment]
    Gate -->|PASS & Merge| CD[Build Docker Image -> GHCR + Promote Prompt]
    Gate -->|FAIL| Block[Block PR Merge]
```

## Quickstart

```bash
cp .env.example .env
uv sync --all-extras

# Run fast deterministic unit tests
make test

# Run local evaluation harness + quality gate check
make eval-local
```
