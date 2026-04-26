"""
train.py
--------
Fine-tunes TinyLlama-1.1B using LoRA (via PEFT) on the DocChat AI datasets.

Handles:
  - GPU / CPU fallback automatically
  - Memory crash recovery via gradient checkpointing + small batch size
  - Saves adapter weights to ./weights/

Usage:
    uv run python train.py --task qa
    uv run python train.py --task toxic
    uv run python train.py --task both
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# ---------------------------------------------------------------------------
# Device detection
# ---------------------------------------------------------------------------
def get_device_info():
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {gpu} — {vram:.1f} GB VRAM detected")
        return "cuda", vram
    else:
        print("[CPU] No GPU found — training will be slow but will work.")
        return "cpu", 0


def load_deps():
    """Lazy import of heavy deps so the script is importable without them."""
    try:
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            TrainingArguments,
            Trainer,
            DataCollatorForLanguageModeling,
        )
        from peft import LoraConfig, get_peft_model, TaskType, PeftModel
        from datasets import Dataset
        return (
            AutoModelForCausalLM, AutoTokenizer,
            TrainingArguments, Trainer,
            DataCollatorForLanguageModeling,
            LoraConfig, get_peft_model, TaskType,
            Dataset,
        )
    except ImportError as e:
        print(f"[ERROR] Missing dependency: {e}")
        print("Run: uv add transformers peft datasets torch accelerate bitsandbytes")
        sys.exit(1)


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
WEIGHTS_DIR = Path("./weights")

LORA_CONFIG = {
    "r": 16,                   # LoRA rank — higher = more capacity, more memory
    "lora_alpha": 32,          # Scaling factor; rule of thumb: 2x rank
    "target_modules": ["q_proj", "v_proj"],   # Attention layers only
    "lora_dropout": 0.05,
    "bias": "none",
}

# Kept conservative to avoid OOM on 4–8 GB VRAM / CPU RAM
TRAIN_CONFIG = {
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,   # Effective batch = 8
    "num_train_epochs": 3,
    "learning_rate": 2e-4,
    "warmup_steps": 10,
    "logging_steps": 5,
    "save_strategy": "epoch",
    "fp16": False,              # Set True if GPU supports it
    "optim": "adamw_torch",
    "max_grad_norm": 0.3,
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_dataset_file(path: str):
    with open(path) as f:
        data = json.load(f)
    return [{"text": d["text"]} for d in data]


def tokenize_dataset(raw_data, tokenizer, max_length=512):
    (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer,
        DataCollatorForLanguageModeling,
        LoraConfig, get_peft_model, TaskType,
        Dataset,
    ) = load_deps()

    ds = Dataset.from_list(raw_data)

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )

    return ds.map(tokenize, batched=True, remove_columns=["text"])


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_task(task: str, device: str, vram_gb: float):
    (
        AutoModelForCausalLM, AutoTokenizer,
        TrainingArguments, Trainer,
        DataCollatorForLanguageModeling,
        LoraConfig, get_peft_model, TaskType,
        Dataset,
    ) = load_deps()

    print(f"\n{'='*50}")
    print(f"  Training task: {task.upper()}")
    print(f"{'='*50}\n")

    # --- Load tokenizer ---
    print(f"[1/5] Loading tokenizer from {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # --- Load base model ---
    print(f"[2/5] Loading base model (this may take a minute)...")
    load_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16 if device == "cuda" else torch.float32,
    }

    # Use 8-bit quantization on low-VRAM GPUs
    if device == "cuda" and vram_gb < 10:
        try:
            from transformers import BitsAndBytesConfig
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            print("  → 8-bit quantization enabled (low VRAM detected)")
        except Exception:
            pass

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

    if device == "cpu":
        model = model.float()  # Ensure full precision on CPU

    model.enable_input_require_grads()

    # --- Apply LoRA ---
    print(f"[3/5] Applying LoRA configuration (r={LORA_CONFIG['r']})...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Load data ---
    print(f"[4/5] Loading and tokenizing {task} dataset...")
    data_map = {
        "qa": "data/qa_train.json",
        "toxic": "data/toxic_train.json",
    }
    raw = load_dataset_file(data_map[task])
    dataset = tokenize_dataset(raw, tokenizer)
    print(f"  → {len(dataset)} training samples")

    # --- Train ---
    print(f"[5/5] Starting training...")
    output_dir = WEIGHTS_DIR / task
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        **TRAIN_CONFIG,
        report_to="none",
        dataloader_pin_memory=(device == "cuda"),
        no_cuda=(device == "cpu"),
        gradient_checkpointing=True,   # Saves memory at cost of speed
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\n[!] GPU OOM — retrying with smaller batch size...")
            torch.cuda.empty_cache()
            training_args.per_device_train_batch_size = 1
            training_args.gradient_accumulation_steps = 16
            trainer.train()
        else:
            raise

    # --- Save ---
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"\n[✓] Weights saved → {output_dir}")
    print(f"    Load with: PeftModel.from_pretrained(base_model, '{output_dir}')")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DocChat AI — LoRA fine-tuning")
    parser.add_argument(
        "--task",
        choices=["qa", "toxic", "both"],
        default="both",
        help="Which task to train: qa, toxic, or both (default: both)",
    )
    args = parser.parse_args()

    device, vram = get_device_info()

    # Prepare datasets first if not already done
    if not Path("data/qa_train.json").exists():
        print("[!] QA training data not found — running prepare_qa.py...")
        import subprocess
        subprocess.run([sys.executable, "data/prepare_qa.py"], check=True)

    if not Path("data/toxic_train.json").exists():
        print("[!] Toxic training data not found — running prepare_toxic.py...")
        import subprocess
        subprocess.run([sys.executable, "data/prepare_toxic.py"], check=True)

    tasks = ["qa", "toxic"] if args.task == "both" else [args.task]
    for task in tasks:
        train_task(task, device, vram)

    print("\n[✓] All training complete.")
    print("    Next: uv run uvicorn api:app --reload")


if __name__ == "__main__":
    main()
