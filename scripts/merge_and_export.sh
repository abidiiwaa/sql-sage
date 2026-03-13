#!/usr/bin/env bash
# Merge LoRA adapter weights into the base model and optionally push to HF Hub.
#
# Why merge? During training, only the LoRA delta weights are saved (~200MB).
# At inference time, you need the full model. Merging bakes the adapter into
# the base weights → a single self-contained model directory that loads with
# standard transformers (no PEFT required, works on CPU).
#
# Usage:
#   bash scripts/merge_and_export.sh
#   HF_REPO_ID=yourname/sql-sage bash scripts/merge_and_export.sh  # also push to HF Hub

set -euo pipefail

ADAPTER_PATH="${ADAPTER_PATH:-outputs/checkpoints/final_adapter}"
MERGED_PATH="${MERGED_PATH:-outputs/merged_model}"
HF_REPO_ID="${HF_REPO_ID:-}"

echo "Merging adapter from: $ADAPTER_PATH"
echo "Output path:          $MERGED_PATH"

python - <<EOF
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

adapter_path = "$ADAPTER_PATH"
merged_path = "$MERGED_PATH"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

print("Loading base model in FP16...")
# Read base model ID from adapter config
import json
with open(f"{adapter_path}/adapter_config.json") as f:
    adapter_config = json.load(f)
base_model_id = adapter_config["base_model_name_or_path"]

base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)

print("Loading adapter and merging...")
model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()  # bake LoRA weights into base weights

print(f"Saving merged model to {merged_path}...")
Path(merged_path).mkdir(parents=True, exist_ok=True)
model.save_pretrained(merged_path, safe_serialization=True)
tokenizer.save_pretrained(merged_path)
print("Done.")
EOF

# Optionally push to HuggingFace Hub
if [ -n "$HF_REPO_ID" ]; then
    echo ""
    echo "Pushing to HuggingFace Hub: $HF_REPO_ID"
    python - <<EOF
from huggingface_hub import HfApi
import os

api = HfApi()
api.create_repo("$HF_REPO_ID", exist_ok=True, private=False)
api.upload_folder(
    folder_path="$MERGED_PATH",
    repo_id="$HF_REPO_ID",
    commit_message="Add sql-sage merged model (QLoRA fine-tuned Phi-3.5-mini on Spider)",
)
print("Model pushed to: https://huggingface.co/$HF_REPO_ID")
EOF
fi

echo ""
echo "Merged model ready at: $MERGED_PATH"
echo "Start the server with: make serve"
