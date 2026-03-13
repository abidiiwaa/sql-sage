"""
Download and prepare the Spider-style dataset for training.

We use b-mc2/sql-create-context (HuggingFace), which contains the full
Spider + WikiSQL corpus (78K examples) with CREATE TABLE schemas already
formatted — the original spider dataset on HF no longer ships schema info.

Output: data/spider/train.jsonl and data/spider/dev.jsonl
"""

import json
import re
from pathlib import Path

from datasets import load_dataset
from rich.console import Console

console = Console()
OUT_DIR = Path(__file__).parent / "spider"

# Use same approximate sizes as the original Spider split
TRAIN_SIZE = 70000
# Remaining examples go to dev


def _extract_db_id(schema_text: str) -> str:
    """Derive a db_id from the first table name in the schema."""
    m = re.search(r"CREATE TABLE\s+(\w+)", schema_text, re.IGNORECASE)
    return m.group(1).lower() if m else "unknown"


def format_example(row: dict) -> dict | None:
    question = (row.get("question") or "").strip()
    schema = (row.get("context") or "").strip()
    sql = (row.get("answer") or "").strip()

    if not question or not schema or not sql:
        return None

    return {
        "db_id": _extract_db_id(schema),
        "question": question,
        "sql": sql,
        "schema": schema,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    console.print("[bold cyan]Downloading sql-create-context dataset from HuggingFace...[/bold cyan]")
    dataset = load_dataset("b-mc2/sql-create-context", split="train")

    all_examples = []
    skipped = 0
    for row in dataset:
        example = format_example(row)
        if example is None:
            skipped += 1
        else:
            all_examples.append(example)

    train_examples = all_examples[:TRAIN_SIZE]
    dev_examples = all_examples[TRAIN_SIZE:]

    for split_name, examples in [("train", train_examples), ("dev", dev_examples)]:
        out_path = OUT_DIR / f"{split_name}.jsonl"
        with open(out_path, "w") as f:
            for r in examples:
                f.write(json.dumps(r) + "\n")
        console.print(f"[green]{split_name}[/green]: {len(examples)} examples written to {out_path}")

    if skipped:
        console.print(f"[yellow]{skipped} examples skipped (missing fields)[/yellow]")
    console.print("[bold green]Spider preparation complete.[/bold green]")


if __name__ == "__main__":
    main()
