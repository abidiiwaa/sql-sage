"""
Inference engine for the FastAPI serving layer.

Loads the merged model once at startup and exposes a generate() function.
Uses greedy decoding (do_sample=False, temperature=None) for deterministic
SQL generation — temperature sampling is for creative tasks, not SQL.
"""

import time
import torch
from pathlib import Path

import sqlglot

from src.model.loader import load_merged_for_inference
from src.model.prompt import format_inference_prompt, extract_sql_from_output
from data.schema_serializer import serialize_schema

# Module-level singletons — loaded once at startup
_model = None
_tokenizer = None
_model_path: str = ""
_device: str = "cpu"


def load_model(model_path: str):
    global _model, _tokenizer, _model_path, _device
    _model_path = model_path
    _model, _tokenizer = load_merged_for_inference(Path(model_path))
    _device = str(next(_model.parameters()).device)
    print(f"Model loaded from {model_path} on {_device}")


def is_loaded() -> bool:
    return _model is not None


def get_device() -> str:
    return _device


def validate_sql(sql: str, dialect: str = "sqlite") -> bool:
    """Use sqlglot to check syntactic validity before returning to the caller."""
    try:
        sqlglot.parse_one(sql, dialect=dialect)
        return True
    except sqlglot.errors.ParseError:
        return False


def generate(
    question: str,
    schema_sql: str,
    dialect: str = "sqlite",
    max_new_tokens: int = 256,
) -> dict:
    """
    Generate a SQL query from a natural language question and schema.

    Returns a dict with:
        sql (str), is_valid (bool), latency_ms (float), tokens_generated (int)
    """
    if not is_loaded():
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # Schema linking + normalization
    schema = serialize_schema(schema_sql, question=question)
    prompt = format_inference_prompt(schema=schema, question=question)

    inputs = _tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    ).to(_model.device)

    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = _model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            repetition_penalty=1.1,
            pad_token_id=_tokenizer.eos_token_id,
        )
    latency_ms = (time.perf_counter() - t0) * 1000

    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    tokens_generated = len(generated_ids)
    raw_output = _tokenizer.decode(generated_ids, skip_special_tokens=True)
    sql = extract_sql_from_output(raw_output)

    is_valid = validate_sql(sql, dialect=dialect)

    return {
        "sql": sql,
        "is_valid": is_valid,
        "latency_ms": round(latency_ms, 2),
        "tokens_generated": tokens_generated,
        "model_path": _model_path,
    }
