"""
utils/model_utils.py
--------------------
Shared utilities for loading the fine-tuned model and running inference.
Both the FastAPI backend and the Streamlit app import from here.
"""

import re
import time
from pathlib import Path
from typing import Optional

import torch

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
WEIGHTS_DIR = Path("./weights")

# Singletons — model loaded once and reused across requests
_models: dict = {}
_tokenizers: dict = {}


def _get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(task: str):
    """
    Loads the fine-tuned LoRA model for the given task ('qa' or 'toxic').
    Falls back to the base model if adapter weights are not found.
    Caches the model in memory to avoid reloading on every request.
    """
    global _models, _tokenizers

    if task in _models:
        return _models[task], _tokenizers[task]

    device = _get_device()
    adapter_path = WEIGHTS_DIR / task

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        tokenizer = AutoTokenizer.from_pretrained(
            str(adapter_path) if adapter_path.exists() else MODEL_ID,
            trust_remote_code=True,
        )
        tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            trust_remote_code=True,
        )

        if adapter_path.exists():
            model = PeftModel.from_pretrained(base_model, str(adapter_path))
            print(f"[model_utils] Loaded fine-tuned model for task='{task}' from {adapter_path}")
        else:
            model = base_model
            print(f"[model_utils] Adapter not found at {adapter_path}. Using base model.")

        model = model.to(device)
        model.eval()

        _models[task] = model
        _tokenizers[task] = tokenizer
        return model, tokenizer

    except Exception as e:
        print(f"[model_utils] Could not load model: {e}")
        return None, None


def generate_answer(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.3,
) -> str:
    """
    Runs inference and returns generated text.
    Temperature kept low for factual tasks (reduces hallucination).
    """
    if model is None:
        return "Model not available. Run train.py first."

    device = _get_device()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=(temperature > 0),
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1,
        )

    # Decode only newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_qa_prompt(doc: str, question: str) -> str:
    return (
        "### Instruction:\n"
        "Answer the question strictly based on the document provided. "
        "If the answer is not in the document, say 'This information is not mentioned in the document.'\n\n"
        f"### Document:\n{doc.strip()}\n\n"
        f"### Question:\n{question.strip()}\n\n"
        "### Answer:\n"
    )


def build_toxic_prompt(comment: str) -> str:
    return (
        "### Comment:\n"
        f"{comment.strip()}\n\n"
        "### Output:\n"
    )


def parse_toxic_output(raw: str) -> dict:
    """
    Parses the model's raw output for toxicity into a structured dict.
    Model output format:
        Label: toxic
        Category: insult
        Explanation: ...
    """
    label = "safe"
    category = "neutral"
    explanation = raw.strip()

    label_match = re.search(r"Label:\s*(toxic|borderline|safe)", raw, re.IGNORECASE)
    cat_match = re.search(r"Category:\s*(.+)", raw)
    exp_match = re.search(r"Explanation:\s*(.+)", raw, re.DOTALL)

    if label_match:
        label = label_match.group(1).lower()
    if cat_match:
        category = cat_match.group(1).strip()
    if exp_match:
        explanation = exp_match.group(1).strip()[:300]

    # Rough confidence heuristic based on label
    confidence_map = {"toxic": 0.85, "borderline": 0.60, "safe": 0.92}
    confidence = confidence_map.get(label, 0.70)

    return {
        "label": label,
        "category": category,
        "explanation": explanation,
        "confidence": confidence,
        "raw_output": raw,
    }
