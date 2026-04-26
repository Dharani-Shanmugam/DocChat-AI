"""
finetune.py
-----------
Fine-tunes TinyLlama using LoRA (via PEFT) on the DocQA + Toxic datasets.

Hardware notes:
  - Tested on RTX 3060 (12GB) and on CPU (slow but works)
  - 4-bit quantization via bitsandbytes reduces VRAM requirement significantly
  - If you run out of memory, lower per_device_train_batch_size to 1

Why LoRA over full fine-tuning:
  Full fine-tuning on a 1.1B model needs 16–20GB VRAM minimum.
  LoRA freezes most weights and trains small adapter matrices (~0.5% of params),
  making this feasible on consumer hardware without sacrificing too much quality.

Usage:
  uv run python train/finetune.py --task docqa
  uv run python train/finetune.py --task toxic
  uv run python train/finetune.py --task both
"""

import argparse
import os
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    prepare_model_for_kbit_training,
)

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CHECKPOINT_DIR = Path("./checkpoints")
DATA_DIR = Path("./data/processed")

# LoRA hyperparams — r=8 is a reasonable default, tried 16 but memory issues
LORA_CONFIG = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],  # just attention projections for now
    bias="none",
)


def detect_device():
    """Figure out what hardware we're running on."""
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        return "cuda"
    else:
        print("No GPU found — falling back to CPU. Training will be slow.")
        return "cpu"


def load_jsonl(path: Path) -> list[dict]:
    examples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def tokenize_dataset(examples, tokenizer, max_length=512):
    """
    Combines instruction + output into a single sequence.
    The model learns to generate the output given the instruction.
    """
    texts = []
    for instr, out in zip(examples["instruction"], examples["output"]):
        # ChatML-style formatting that TinyLlama understands
        text = (
            f"<|system|>You are a helpful AI assistant.</s>\n"
            f"<|user|>{instr}</s>\n"
            f"<|assistant|>{out}</s>"
        )
        texts.append(text)

    tokenized = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding="max_length",
        return_tensors=None,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def train(task: str, device: str):
    print(f"\n{'='*50}")
    print(f"Starting training: {task}")
    print(f"{'='*50}\n")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model — 4bit if GPU available, else float32
    if device == "cuda":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # CPU path — no quantization, just load normally
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )

    # Wrap with LoRA adapters
    model = get_peft_model(model, LORA_CONFIG)
    model.print_trainable_parameters()

    # Load dataset
    if task == "docqa":
        train_file = DATA_DIR / "docqa_train.jsonl"
        val_file = DATA_DIR / "docqa_val.jsonl"
        out_dir = CHECKPOINT_DIR / "docqa"
    elif task == "toxic":
        train_file = DATA_DIR / "toxic_train.jsonl"
        val_file = DATA_DIR / "toxic_val.jsonl"
        out_dir = CHECKPOINT_DIR / "toxic"
    else:
        raise ValueError(f"Unknown task: {task}")

    if not train_file.exists():
        raise FileNotFoundError(
            f"Dataset not found at {train_file}. "
            "Run data/prepare_docqa.py and data/prepare_toxic.py first."
        )

    train_raw = load_jsonl(train_file)
    val_raw = load_jsonl(val_file)

    train_ds = Dataset.from_list(train_raw)
    val_ds = Dataset.from_list(val_raw)

    # Tokenize
    train_ds = train_ds.map(
        lambda ex: tokenize_dataset(ex, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    val_ds = val_ds.map(
        lambda ex: tokenize_dataset(ex, tokenizer),
        batched=True,
        remove_columns=val_ds.column_names,
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=3,
        per_device_train_batch_size=2 if device == "cuda" else 1,
        per_device_eval_batch_size=2 if device == "cuda" else 1,
        gradient_accumulation_steps=4,
        warmup_steps=10,
        learning_rate=2e-4,
        fp16=(device == "cuda"),
        logging_steps=5,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        report_to="none",  # disable wandb etc.
        dataloader_num_workers=0,  # avoids issues on Windows
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("Starting training loop...")
    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\nOOM error! Try reducing batch size to 1.")
            print("Edit training_args: per_device_train_batch_size=1")
            raise
        raise

    print(f"\nTraining done. Saving model to {out_dir}/final")
    model.save_pretrained(str(out_dir / "final"))
    tokenizer.save_pretrained(str(out_dir / "final"))
    print("Done!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=["docqa", "toxic", "both"],
        default="both",
        help="Which task to train on",
    )
    args = parser.parse_args()

    device = detect_device()

    if args.task == "both":
        train("docqa", device)
        train("toxic", device)
    else:
        train(args.task, device)


if __name__ == "__main__":
    main()
