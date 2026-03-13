"""
Training entry point.

Uses TRL's SFTTrainer which handles:
- DataCollatorForCompletionOnlyLM: masks prompt tokens so loss is only
  computed on the SQL completion. This is a correctness requirement —
  including prompt tokens in the loss wastes gradient signal and dilutes
  the training objective. Most tutorials skip this.
- Packing: concatenates short examples into full-length sequences to
  maximize GPU utilization.
"""

import json
import os
import random
from pathlib import Path

import torch
import wandb
import yaml
from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM

from src.model.loader import load_for_training
from src.model.prompt import format_train_example, format_inference_prompt, RESPONSE_TEMPLATE
from src.training.callbacks import WandbSQLPredictionCallback
from data.schema_serializer import serialize_schema


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_hf_dataset(examples: list[dict], max_seq_length: int) -> Dataset:
    """Convert raw examples into a HuggingFace Dataset with formatted prompts."""
    texts = []
    for ex in examples:
        schema = serialize_schema(ex["schema"], question=ex["question"])
        text = format_train_example(schema=schema, question=ex["question"], sql=ex["sql"])
        texts.append({"text": text})
    return Dataset.from_list(texts)


def train(config_path: str = "configs/train_config.yaml", lora_config_path: str = "configs/lora_config.yaml"):
    # ── Load configs ──────────────────────────────────────────────────────────
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    with open(lora_config_path) as f:
        lora_cfg = yaml.safe_load(f)["lora"]

    model_cfg = cfg["model"]
    bnb_cfg = cfg["quantization"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]
    wandb_cfg = cfg["wandb"]

    # ── W&B init ──────────────────────────────────────────────────────────────
    wandb.init(
        project=os.getenv("WANDB_PROJECT", wandb_cfg["project"]),
        name=train_cfg.get("run_name", "sql-sage-run"),
        tags=wandb_cfg.get("tags", []),
        config={
            "model": model_cfg,
            "quantization": bnb_cfg,
            "lora": lora_cfg,
            "data": data_cfg,
            "training": train_cfg,
        },
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    data_dir = Path("data/spider")
    train_examples = load_jsonl(data_dir / "train.jsonl")
    dev_examples = load_jsonl(data_dir / "dev.jsonl")

    # Optionally subsample training data (useful for quick ablation runs)
    fraction = data_cfg.get("train_fraction", 1.0)
    if fraction < 1.0:
        k = int(len(train_examples) * fraction)
        train_examples = random.sample(train_examples, k)

    # Hold out a slice of train for val loss (dev is reserved for EX% eval)
    val_frac = data_cfg.get("val_fraction", 0.1)
    n_val = int(len(train_examples) * val_frac)
    random.shuffle(train_examples)
    val_examples = train_examples[:n_val]
    train_examples = train_examples[n_val:]

    max_seq = data_cfg.get("max_seq_length", 1024)
    train_dataset = build_hf_dataset(train_examples, max_seq)
    val_dataset = build_hf_dataset(val_examples, max_seq)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Dev: {len(dev_examples)}")

    # ── Load model + tokenizer ────────────────────────────────────────────────
    model, tokenizer = load_for_training(
        model_id=model_cfg["base_model_id"],
        bnb_cfg=bnb_cfg,
        lora_cfg=lora_cfg,
    )

    # ── Data collator — prompt token masking ─────────────────────────────────
    # Only compute loss on the SQL tokens that follow RESPONSE_TEMPLATE.
    # This is the key correctness step: without it, the model wastes gradient
    # signal learning to reproduce the schema and question verbatim.
    collator = DataCollatorForCompletionOnlyLM(
        response_template=RESPONSE_TEMPLATE,
        tokenizer=tokenizer,
    )

    # ── W&B sample prediction callback ───────────────────────────────────────
    callback_examples = []
    for ex in random.sample(dev_examples, min(wandb_cfg.get("num_sample_predictions", 5), len(dev_examples))):
        schema = serialize_schema(ex["schema"], question=ex["question"])
        callback_examples.append({
            "prompt": format_inference_prompt(schema=schema, question=ex["question"]),
            "gold_sql": ex["sql"],
            "question": ex["question"],
        })

    prediction_callback = WandbSQLPredictionCallback(
        eval_examples=callback_examples,
        tokenizer=tokenizer,
        model=model,
        num_samples=wandb_cfg.get("num_sample_predictions", 5),
    )

    # ── Training arguments ────────────────────────────────────────────────────
    training_args = TrainingArguments(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
        optim=train_cfg["optim"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        logging_steps=train_cfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        load_best_model_at_end=train_cfg["load_best_model_at_end"],
        metric_for_best_model=train_cfg["metric_for_best_model"],
        report_to="wandb",
        run_name=train_cfg.get("run_name", "sql-sage"),
    )

    # ── SFTTrainer ────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=max_seq,
        data_collator=collator,
        args=training_args,
        callbacks=[prediction_callback],
    )

    trainer.train()

    # Save final adapter weights
    output_dir = Path(train_cfg["output_dir"]) / "final_adapter"
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Adapter saved to {output_dir}")

    wandb.finish()


if __name__ == "__main__":
    train()
