"""
Evaluation entry point.

Runs inference over the Spider dev set, computes Execution Accuracy,
and logs all results to W&B as a run artifact.

Spider hardness labels: we approximate hardness by query complexity
(number of clauses, JOINs, subqueries) since Spider's official hardness
classifier requires their Java tool. This gives a good proxy.
"""

import json
import os
import sqlite3
from pathlib import Path

import torch
import wandb
import yaml
from tqdm import tqdm

from src.model.loader import load_merged_for_inference
from src.model.prompt import format_inference_prompt, extract_sql_from_output
from src.evaluation.executor import compare_results
from src.evaluation.metrics import EvalResult
from data.schema_serializer import serialize_schema


SPIDER_DB_DIR = Path("data/spider/database")


def classify_hardness(sql: str) -> str:
    """
    Approximate Spider hardness from SQL structure.
    This is a proxy — the official classifier uses Yale's Java tool.
    """
    sql_upper = sql.upper()
    n_joins = sql_upper.count(" JOIN ")
    n_subqueries = sql_upper.count("SELECT") - 1
    has_nested = "IN (SELECT" in sql_upper or "EXISTS (SELECT" in sql_upper
    has_group = "GROUP BY" in sql_upper
    has_having = "HAVING" in sql_upper
    has_union = "UNION" in sql_upper or "INTERSECT" in sql_upper or "EXCEPT" in sql_upper

    complexity = n_joins * 2 + n_subqueries * 3 + has_nested * 3 + has_group + has_having * 2 + has_union * 2

    if complexity == 0:
        return "easy"
    elif complexity <= 2:
        return "medium"
    elif complexity <= 5:
        return "hard"
    else:
        return "extra"


def generate_sql(model, tokenizer, prompt: str, max_new_tokens: int = 256) -> str:
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return extract_sql_from_output(raw)


def evaluate(
    merged_model_path: str = "outputs/merged_model",
    dev_data_path: str = "data/spider/dev.jsonl",
    output_path: str = "outputs/eval_predictions.jsonl",
    log_to_wandb: bool = True,
):
    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading merged model from {merged_model_path}...")
    model, tokenizer = load_merged_for_inference(merged_model_path)

    # ── Load dev data ─────────────────────────────────────────────────────────
    with open(dev_data_path) as f:
        dev_examples = [json.loads(line) for line in f if line.strip()]
    print(f"Evaluating on {len(dev_examples)} dev examples...")

    # ── W&B init ──────────────────────────────────────────────────────────────
    if log_to_wandb and wandb.run is None:
        wandb.init(
            project=os.getenv("WANDB_PROJECT", "sql-sage"),
            name="eval-spider-dev",
            job_type="eval",
        )

    # ── Evaluation loop ───────────────────────────────────────────────────────
    metrics = EvalResult()
    predictions = []
    wandb_rows = []

    for ex in tqdm(dev_examples, desc="Evaluating"):
        db_id = ex.get("db_id", "")
        db_path = SPIDER_DB_DIR / db_id / f"{db_id}.sqlite"

        schema = serialize_schema(ex["schema"], question=ex["question"])
        prompt = format_inference_prompt(schema=schema, question=ex["question"])

        predicted_sql = generate_sql(model, tokenizer, prompt)
        hardness = classify_hardness(ex["sql"])

        # Execute both against the actual SQLite database
        if db_path.exists():
            comparison = compare_results(db_path, predicted_sql, ex["sql"])
        else:
            # DB not available — mark as invalid (won't happen in normal setup)
            comparison = {
                "exact_match": False,
                "predicted_valid": False,
                "gold_valid": False,
                "predicted_error": "DB_NOT_FOUND",
                "predicted_rows": 0,
                "gold_rows": 0,
            }

        metrics.update(comparison, hardness=hardness)

        record = {
            "db_id": db_id,
            "question": ex["question"],
            "gold_sql": ex["sql"],
            "predicted_sql": predicted_sql,
            "hardness": hardness,
            **comparison,
        }
        predictions.append(record)
        wandb_rows.append([
            ex["question"][:80],
            ex["sql"][:80],
            predicted_sql[:80],
            hardness,
            "✓" if comparison["exact_match"] else "✗",
            comparison.get("predicted_error") or "",
        ])

    # ── Save predictions ──────────────────────────────────────────────────────
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for rec in predictions:
            f.write(json.dumps(rec) + "\n")

    metrics.print_report()

    # ── Log to W&B ────────────────────────────────────────────────────────────
    if log_to_wandb and wandb.run is not None:
        summary = metrics.summary()
        wandb.log({f"eval/{k}": v for k, v in summary.items()})

        pred_table = wandb.Table(
            columns=["question", "gold_sql", "predicted_sql", "hardness", "match", "error"],
            data=wandb_rows,
        )
        wandb.log({"eval/predictions": pred_table})

        # Log predictions file as a versioned artifact
        artifact = wandb.Artifact("spider-dev-predictions", type="eval_output")
        artifact.add_file(output_path)
        wandb.log_artifact(artifact)

        wandb.finish()

    return metrics


if __name__ == "__main__":
    evaluate()
