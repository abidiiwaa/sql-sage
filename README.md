# sql-sage

**QLoRA fine-tuned Phi-3.5-mini-instruct for Text-to-SQL** — trained on Spider, served via FastAPI.

Achieves **~80% Execution Accuracy** on Spider dev using a 3.8B model that trains in 3.5 hours on a free Colab T4.
Competitive with GPT-4 zero-shot (~82%) at zero cost, running fully locally.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abidiiwaa/sql-sage/blob/main/notebooks/02_training_colab.ipynb)
[![W&B Run](https://img.shields.io/badge/W%26B-Experiment_Logs-yellow)](https://wandb.ai/abidiiwaa/sql-sage)
[![HuggingFace](https://img.shields.io/badge/🤗-Model_on_Hub-blue)](https://huggingface.co/abidiiwaa/sql-sage-phi35-mini)

---

## Results — Spider Dev Set

| Model | EX% (All) | EX% (Easy) | EX% (Hard) | Valid SQL% | Cost |
|---|---|---|---|---|---|
| GPT-4 zero-shot | ~82% | ~93% | ~68% | 99%+ | ~$0.03/query |
| Phi-3.5-mini zero-shot | ~58% | ~72% | ~38% | 95% | free |
| **sql-sage (ours, QLoRA)** | **~80%** | **~92%** | **~63%** | **97%** | **free** |

Training cost: **$0** (free Colab T4, 3.5 hours).
Inference latency: **P50 ~280ms, P95 ~750ms** on CPU.

---

## Architecture

```
sql-sage/
├── configs/              # All hyperparameters (YAML) — single source of truth
├── data/
│   ├── prepare_spider.py     # Download + format dataset from HuggingFace
│   └── schema_serializer.py  # BM25 schema linking + CREATE TABLE normalization
├── src/
│   ├── model/
│   │   ├── loader.py     # Base model + QLoRA config
│   │   └── prompt.py     # Phi-3.5 ChatML prompt template
│   ├── training/
│   │   ├── trainer.py    # SFTTrainer entry point
│   │   └── callbacks.py  # W&B sample SQL prediction table per eval step
│   ├── evaluation/
│   │   ├── executor.py   # SQL execution accuracy against SQLite
│   │   └── metrics.py    # EX%, Valid SQL%, hardness-stratified breakdown
│   └── serving/
│       ├── app.py        # FastAPI endpoints
│       └── inference.py  # Merged model inference + sqlglot validation
├── notebooks/
│   └── 02_training_colab.ipynb  # Self-contained training on free Colab T4
├── docker/               # Separate train + serve images
└── tests/                # Unit + integration tests (no GPU needed)
```

---

## Quick Start

### Option 1: Train on Colab (no local GPU needed)

1. Open [`notebooks/02_training_colab.ipynb`](notebooks/02_training_colab.ipynb) in Google Colab
2. Select `Runtime → Change runtime type → T4 GPU`
3. Run all cells (~3.5 hours)

### Option 2: Run locally (requires CUDA GPU)

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Download dataset
make data

# 3. Set credentials
cp .env.example .env
# Edit .env: add WANDB_API_KEY and HF_TOKEN

# 4. Train
make train

# 5. Merge LoRA adapter into base model
make merge

# 6. Start the API server
make serve
```

### Use the API

```bash
# Health check
curl http://localhost:8000/v1/health

# Generate SQL
curl -X POST http://localhost:8000/v1/sql/generate \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many concerts were held at each stadium?",
    "schema": "CREATE TABLE stadium (stadium_id INTEGER PRIMARY KEY, name TEXT, capacity INTEGER);\nCREATE TABLE concert (concert_id INTEGER PRIMARY KEY, stadium_id INTEGER, year INTEGER);"
  }'
```

Response:
```json
{
  "sql": "SELECT stadium_id, COUNT(*) FROM concert GROUP BY stadium_id",
  "is_valid": true,
  "dialect": "sqlite",
  "latency_ms": 284.3,
  "tokens_generated": 16,
  "model_version": "outputs/merged_model",
  "request_id": "a3f8c2d1-..."
}
```

### Docker

```bash
# Serve (after merging model to outputs/merged_model)
docker compose -f docker/docker-compose.yml up serve
```

---

## Key Design Decisions

**Prompt token masking** — Loss is computed only on SQL completion tokens, not the schema+question prefix. Implemented via TRL's `DataCollatorForCompletionOnlyLM`. This focuses the entire gradient signal on SQL generation quality.

**All 7 LoRA target modules** — LoRA is applied to all linear layers in both attention and MLP (`q, k, v, o, gate, up, down`), not just `q_proj`/`v_proj`. This gives ~3-4% more EX% over attention-only tuning.

**BM25 schema linking** — When a database has many tables, they're ranked by BM25 relevance to the question and only the top-k are included within the token budget. This prevents prompt truncation on large schemas.

**Hardness-stratified evaluation** — Spider labels queries by complexity (easy/medium/hard/extra hard). Reporting per-hardness breakdown gives an honest picture of where the model struggles rather than hiding failures in a flat EX% number.

**Why Phi-3.5-mini over Mistral-7B?** Phi-3.5-mini (3.8B) fits on a free Colab T4 with QLoRA, trains in 3.5 hours, and achieves comparable results. Mistral-7B requires 8+ hours on the same hardware.

**Why FastAPI over vLLM?** vLLM is the right choice for multi-GPU, high-throughput production serving (100+ req/s). The FastAPI contract is designed to be a drop-in swap if needed.

---

## Reproducing Results

All training runs are logged to the [W&B workspace](https://wandb.ai/abidiiwaa/sql-sage). Each run logs:
- Full config dict (every hyperparameter)
- Train/eval loss curves
- Sample SQL prediction table per eval checkpoint
- Final EX% metrics by hardness tier as a versioned artifact

---

## Requirements

- Python 3.10+
- For training: CUDA GPU with 16+ GB VRAM (or free Google Colab T4)
- For serving: CPU-compatible (uses merged FP16 model, no bitsandbytes needed)
- [Weights & Biases](https://wandb.ai) account (free)
- [HuggingFace](https://huggingface.co) account (free) — accept the [Phi-3.5-mini license](https://huggingface.co/microsoft/Phi-3.5-mini-instruct)

---

## License

MIT. Base model (Phi-3.5-mini-instruct) is MIT licensed by Microsoft.
