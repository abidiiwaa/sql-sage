"""
Prompt template for Phi-3.5-mini-instruct.

Phi-3.5 uses the ChatML format natively:
  <|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n

Key design decisions:
- Schema comes BEFORE the question (empirically better for SQL generation
  as the model attends to column names while reading the question).
- We ask for SQL only — no explanation — to keep output deterministic.
- The assistant turn in training examples ends with <|end|> so the model
  learns to stop after the query.
"""

SYSTEM_PROMPT = (
    "You are an expert SQL assistant. Given a database schema and a natural "
    "language question, generate a valid SQLite query that answers the question. "
    "Output ONLY the SQL query with no explanation, markdown, or extra text."
)

# Used during training (includes the gold SQL completion)
TRAIN_TEMPLATE = (
    "<|system|>\n{system}<|end|>\n"
    "<|user|>\n"
    "### Database Schema\n{schema}\n\n"
    "### Question\n{question}\n"
    "<|end|>\n"
    "<|assistant|>\n"
    "{sql}<|end|>"
)

# Used during inference (no SQL — model completes from here)
INFERENCE_TEMPLATE = (
    "<|system|>\n{system}<|end|>\n"
    "<|user|>\n"
    "### Database Schema\n{schema}\n\n"
    "### Question\n{question}\n"
    "<|end|>\n"
    "<|assistant|>\n"
)

# The token string that marks the start of the assistant completion.
# DataCollatorForCompletionOnlyLM uses this to find where to start computing loss.
RESPONSE_TEMPLATE = "<|assistant|>\n"


def format_train_example(schema: str, question: str, sql: str) -> str:
    """Format a training example with the gold SQL completion."""
    return TRAIN_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        schema=schema,
        question=question,
        sql=sql,
    )


def format_inference_prompt(schema: str, question: str) -> str:
    """Format an inference prompt (no SQL — model will generate it)."""
    return INFERENCE_TEMPLATE.format(
        system=SYSTEM_PROMPT,
        schema=schema,
        question=question,
    )


def extract_sql_from_output(raw_output: str) -> str:
    """
    Extract the SQL from model output.
    The model is trained to output SQL only, but sometimes adds trailing text.
    We stop at the first semicolon or end-of-string.
    """
    # Strip the prompt prefix if the full sequence was returned
    if RESPONSE_TEMPLATE in raw_output:
        raw_output = raw_output.split(RESPONSE_TEMPLATE)[-1]

    # Remove Phi-3.5 end tokens
    for token in ["<|end|>", "<|endoftext|>", "</s>"]:
        raw_output = raw_output.replace(token, "")

    sql = raw_output.strip()

    # If multi-line, take everything up to first blank line after a semicolon
    if "\n\n" in sql:
        sql = sql.split("\n\n")[0]

    return sql.strip()
