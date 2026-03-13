.PHONY: help install data train eval serve merge test lint clean

# ── Default target ────────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "  sql-sage — QLoRA fine-tuned Phi-3.5-mini for Text-to-SQL"
	@echo ""
	@echo "  make install    Install all dependencies"
	@echo "  make data       Download and prepare the Spider dataset"
	@echo "  make train      Run training (requires GPU — use Colab if no local GPU)"
	@echo "  make eval       Run evaluation on Spider dev set"
	@echo "  make merge      Merge LoRA adapter into base model + push to HF Hub"
	@echo "  make serve      Start the FastAPI server (CPU-compatible)"
	@echo "  make test       Run unit + integration tests"
	@echo "  make lint       Lint with ruff"
	@echo "  make clean      Remove generated outputs"
	@echo ""

# ── Setup ─────────────────────────────────────────────────────────────────────
install:
	pip install -e ".[dev]"

# ── Data ──────────────────────────────────────────────────────────────────────
data:
	python data/prepare_spider.py

# ── Training ──────────────────────────────────────────────────────────────────
# Requires a CUDA GPU. If you don't have one locally, run notebooks/02_training_colab.ipynb
# on Google Colab (free T4 GPU).
train:
	python -m src.training.trainer \
		--config configs/train_config.yaml \
		--lora-config configs/lora_config.yaml

# ── Evaluation ────────────────────────────────────────────────────────────────
eval:
	python -m src.evaluation.evaluate \
		--merged-model-path outputs/merged_model \
		--dev-data data/spider/dev.jsonl \
		--output outputs/eval_predictions.jsonl

# ── Merge LoRA weights ────────────────────────────────────────────────────────
merge:
	bash scripts/merge_and_export.sh

# ── Serving ───────────────────────────────────────────────────────────────────
serve:
	MODEL_PATH=outputs/merged_model \
	uvicorn src.serving.app:app --host 0.0.0.0 --port 8000 --reload

serve-docker:
	docker compose -f docker/docker-compose.yml up serve

# ── Testing ───────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --tb=short

test-fast:
	pytest tests/ -v --tb=short -x -q

# ── Lint ──────────────────────────────────────────────────────────────────────
lint:
	ruff check src/ data/ tests/
	ruff format --check src/ data/ tests/

format:
	ruff format src/ data/ tests/

# ── Clean ─────────────────────────────────────────────────────────────────────
clean:
	rm -rf outputs/checkpoints outputs/eval_predictions.jsonl
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
