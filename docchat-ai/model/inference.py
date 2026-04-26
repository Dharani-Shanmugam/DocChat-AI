"""
inference.py
------------
Handles model inference for both DocQA and Toxic detection.

Strategy:
  1. If a local fine-tuned checkpoint exists → load and use it
  2. If not (or if it fails to load) → fall back to Anthropic API

This lets the app work out of the box even before training is done,
and also makes it usable on machines without a GPU.

The prompts sent to the API closely mirror what the fine-tuned model
was trained on, so behavior stays consistent either way.
"""

import os
import re
import json
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

_LOCAL_MODEL = None
_LOCAL_TOKENIZER = None
_USE_LOCAL = False


def _try_load_local_model(model_path: str) -> bool:
    """
    Attempt to load a locally fine-tuned model.
    Returns True if successful, False otherwise.
    """
    global _LOCAL_MODEL, _LOCAL_TOKENIZER, _USE_LOCAL

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        path = Path(model_path)
        if not path.exists():
            return False

        print(f"Loading local model from {path}...")
        _LOCAL_TOKENIZER = AutoTokenizer.from_pretrained(str(path))
        _LOCAL_MODEL = AutoModelForCausalLM.from_pretrained(
            str(path),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True,
        )
        _LOCAL_MODEL.eval()
        _USE_LOCAL = True
        print("Local model loaded successfully.")
        return True

    except Exception as e:
        print(f"Could not load local model: {e}")
        print("Falling back to Anthropic API.")
        return False


def _local_generate(prompt: str, max_new_tokens: int = 256) -> str:
    """Run inference on the locally loaded model."""
    import torch

    inputs = _LOCAL_TOKENIZER(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    with torch.no_grad():
        output = _LOCAL_MODEL.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            pad_token_id=_LOCAL_TOKENIZER.eos_token_id,
        )

    # decode only the generated part
    input_len = inputs["input_ids"].shape[1]
    generated = output[0][input_len:]
    return _LOCAL_TOKENIZER.decode(generated, skip_special_tokens=True).strip()


def _api_generate(system_prompt: str, user_prompt: str) -> str:
    """Call Anthropic API as fallback."""
    import anthropic

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not set. Either train a local model or set the API key."
        )

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=512,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return message.content[0].text.strip()


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------

def init_model():
    """Call once at startup. Tries local model first, then API."""
    local_path = os.getenv("LOCAL_MODEL_PATH", "")
    if local_path:
        _try_load_local_model(local_path)
    else:
        print("LOCAL_MODEL_PATH not set. Using Anthropic API for inference.")


def answer_from_doc(document: str, question: str) -> str:
    """
    Answers a question strictly from the provided document.
    Returns 'Not mentioned in the document' if the answer isn't there.
    """
    if not document.strip():
        return "Please provide a document first."
    if not question.strip():
        return "Please enter a question."

    # Truncate very long docs — crude but works for now
    max_chars = int(os.getenv("MAX_DOC_TOKENS", 2048)) * 4
    if len(document) > max_chars:
        document = document[:max_chars] + "\n[... document truncated ...]"

    if _USE_LOCAL:
        prompt = (
            f"<|system|>You are a helpful AI assistant.</s>\n"
            f"<|user|>Answer the question using ONLY the information in the document below. "
            f"If the answer is not in the document, respond with exactly: "
            f"'Not mentioned in the document'\n\n"
            f"<doc>\n{document}\n</doc>\n\n"
            f"<question>\n{question}\n</question></s>\n"
            f"<|assistant|>"
        )
        return _local_generate(prompt)
    else:
        system = (
            "You are a document Q&A assistant. You answer questions ONLY from "
            "the provided document. If the answer is not explicitly stated in the "
            "document, you must respond with exactly: 'Not mentioned in the document'. "
            "Do not use any outside knowledge. Keep answers concise."
        )
        user = (
            f"Document:\n{document}\n\n"
            f"Question: {question}"
        )
        return _api_generate(system, user)


def detect_toxicity(comment: str) -> dict:
    """
    Classifies a comment for toxicity.
    Returns a dict with: label, confidence, reason
    """
    if not comment.strip():
        return {"label": "safe", "confidence": 0, "reason": "Empty input.", "raw": ""}

    if _USE_LOCAL:
        prompt = (
            f"<|system|>You are a helpful AI assistant.</s>\n"
            f"<|user|>Analyze the following comment and classify it.\n"
            f"Return: label, confidence (0-100), and a short reason.\n\n"
            f"### Comment:\n{comment}</s>\n"
            f"<|assistant|>"
        )
        raw = _local_generate(prompt)
    else:
        system = (
            "You are a content moderation assistant. Classify comments into exactly one "
            "of these labels: safe, toxic, insult, threat, spam, ambiguous.\n"
            "Respond in this exact format:\n"
            "Label: <label>\n"
            "Confidence: <number>%\n"
            "Reason: <one sentence explanation>"
        )
        user = f"### Comment:\n{comment}"
        raw = _api_generate(system, user)

    return _parse_toxicity_output(raw, comment)


def _parse_toxicity_output(raw: str, original_comment: str) -> dict:
    """
    Parses the model's raw output into structured fields.
    Model outputs aren't always perfectly formatted so this handles variation.
    """
    result = {
        "label": "unknown",
        "confidence": 50,
        "reason": "Could not parse model output.",
        "raw": raw,
    }

    # Try to extract label
    label_match = re.search(r"label[:\s]+([a-zA-Z]+)", raw, re.IGNORECASE)
    if label_match:
        result["label"] = label_match.group(1).lower()

    # Extract confidence
    conf_match = re.search(r"confidence[:\s]+(\d+)", raw, re.IGNORECASE)
    if conf_match:
        result["confidence"] = int(conf_match.group(1))

    # Extract reason
    reason_match = re.search(r"reason[:\s]+(.+?)(?:\n|$)", raw, re.IGNORECASE | re.DOTALL)
    if reason_match:
        result["reason"] = reason_match.group(1).strip()

    # Fallback: if we got nothing useful, try keyword detection
    if result["label"] == "unknown":
        comment_lower = original_comment.lower()
        if any(w in comment_lower for w in ["hate", "kill", "die", "trash"]):
            result["label"] = "toxic"
            result["confidence"] = 65
            result["reason"] = "Contains potentially harmful language (heuristic fallback)."
        else:
            result["label"] = "safe"
            result["confidence"] = 60
            result["reason"] = "No clear harmful signals detected (heuristic fallback)."

    return result


def batch_predict(comments: list[str]) -> list[dict]:
    """Runs toxicity detection on a list of comments."""
    return [detect_toxicity(c) for c in comments]
