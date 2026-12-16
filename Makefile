.PHONY: lint typecheck test eval-local sync-dataset api docker-build

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy src/

test:
	uv run pytest tests/unit -v

eval-local:
	uv run python -m src.evals.runner --dataset datasets/golden_smoke.jsonl --output eval_results.json --report eval_report.md
	uv run python -m src.evals.gate --results eval_results.json --thresholds eval_config/thresholds.yaml

sync-dataset:
	uv run python -m src.evals.dataset_sync --dataset datasets/golden_smoke.jsonl

api:
	uv run uvicorn src.app.main:app --host 0.0.0.0 --port 8002 --reload

docker-build:
	docker build -t llm-eval-app:local .
