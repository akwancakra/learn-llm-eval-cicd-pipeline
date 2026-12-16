from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.app.observability import get_langfuse_client


def sync_to_langfuse(dataset_path: Path, dataset_name: str = "support-assistant-golden") -> int:
    items = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    client = get_langfuse_client()
    if client is None:
        print(f"Dry-run: validated {len(items)} items for Langfuse dataset '{dataset_name}'.")
        return len(items)

    client.create_dataset(name=dataset_name)
    for item in items:
        client.create_dataset_item(
            dataset_name=dataset_name,
            id=item["id"],
            input={"question": item["question"], "category": item["category"]},
            expected_output={
                "expected_facts": item.get("expected_facts", []),
                "expected_grounded": item["expected_grounded"],
            },
        )
    client.flush()
    print(f"Synced {len(items)} items to Langfuse dataset '{dataset_name}'.")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync local golden JSONL dataset to Langfuse.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--name", default="support-assistant-golden")
    args = parser.parse_args()
    sync_to_langfuse(Path(args.dataset), dataset_name=args.name)


if __name__ == "__main__":
    main()
