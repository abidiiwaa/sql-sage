"""
Custom W&B callback that logs sample SQL predictions at each evaluation step.

Why this matters for your portfolio:
- W&B loss curves are standard. Every fine-tuning project has them.
- A table of actual SQL predictions — question vs gold vs predicted — shows
  qualitative understanding of what the model is learning. Reviewers who
  know the field will look at this table, not just the loss curve.
- It also catches obvious failure modes early (e.g. model outputting blank
  strings, or copying the question verbatim) before a full eval run.
"""

import random
import wandb
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments


class WandbSQLPredictionCallback(TrainerCallback):
    """
    At each eval step, generate SQL for a fixed set of held-out examples
    and log them as a W&B Table. The table persists across steps so you
    can track qualitative improvement over training.
    """

    def __init__(self, eval_examples: list[dict], tokenizer, model, num_samples: int = 5):
        """
        Args:
            eval_examples: List of dicts with keys 'prompt', 'gold_sql', 'question'.
            tokenizer: The tokenizer.
            model: The model (will be used in eval mode).
            num_samples: How many examples to log per eval step.
        """
        self.examples = random.sample(eval_examples, min(num_samples, len(eval_examples)))
        self.tokenizer = tokenizer
        self.model = model
        self.step = 0

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        import torch

        if wandb.run is None:
            return

        self.step += 1
        rows = []

        self.model.eval()
        with torch.no_grad():
            for ex in self.examples:
                inputs = self.tokenizer(
                    ex["prompt"],
                    return_tensors="pt",
                    truncation=True,
                    max_length=1024,
                ).to(self.model.device)

                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                # Decode only the generated tokens (not the prompt)
                generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
                predicted_sql = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

                rows.append(
                    [
                        ex["question"],
                        ex["gold_sql"],
                        predicted_sql,
                        "✓" if _sql_roughly_matches(predicted_sql, ex["gold_sql"]) else "✗",
                    ]
                )

        table = wandb.Table(
            columns=["question", "gold_sql", "predicted_sql", "rough_match"],
            data=rows,
        )
        wandb.log({"eval/sample_predictions": table, "trainer/global_step": state.global_step})


def _sql_roughly_matches(pred: str, gold: str) -> bool:
    """
    Coarse lexical match — not execution accuracy, just a quick sanity check
    for the W&B table. Real EX% is computed by evaluate.py.
    """
    def normalize(s: str) -> str:
        return " ".join(s.lower().split())
    return normalize(pred) == normalize(gold)
