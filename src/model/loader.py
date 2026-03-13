"""
Model and tokenizer loading with QLoRA configuration.

QLoRA = Quantized LoRA. The base model weights are frozen in 4-bit NF4
quantization (saving ~75% VRAM vs FP32), while LoRA adapter weights are
trained in BF16. At inference time, adapters are merged back into the base
weights for a single clean model.
"""

import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, PeftModel


def load_tokenizer(model_id: str) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    # Phi-3.5 doesn't set a pad token by default; use eos token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for SFT loss masking
    return tokenizer


def load_base_model(model_id: str, bnb_cfg: dict) -> AutoModelForCausalLM:
    """Load the base model in 4-bit NF4 quantization (QLoRA)."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bnb_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=bnb_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=getattr(
            torch, bnb_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
        ),
        bnb_4bit_use_double_quant=bnb_cfg.get("bnb_4bit_use_double_quant", True),
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model.config.use_cache = False  # disable KV cache during training
    model.config.pretraining_tp = 1
    return model


def apply_lora(model: AutoModelForCausalLM, lora_cfg: dict) -> AutoModelForCausalLM:
    """Wrap the quantized base model with LoRA adapters."""
    lora_config = LoraConfig(
        r=lora_cfg.get("r", 32),
        lora_alpha=lora_cfg.get("lora_alpha", 64),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg.get(
            "target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    return get_peft_model(model, lora_config)


def load_for_training(
    model_id: str, bnb_cfg: dict, lora_cfg: dict
) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Full pipeline: base model → quantize → apply LoRA → return."""
    tokenizer = load_tokenizer(model_id)
    model = load_base_model(model_id, bnb_cfg)
    model = apply_lora(model, lora_cfg)
    model.print_trainable_parameters()
    return model, tokenizer


def load_merged_for_inference(merged_model_path: str | Path) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Load the merged model (LoRA weights baked into base weights) for inference.
    Uses FP16 and CPU-compatible settings — no bitsandbytes required.
    """
    path = str(merged_model_path)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        path,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    if device == "cpu":
        model = model.to("cpu")

    model.eval()
    return model, tokenizer
