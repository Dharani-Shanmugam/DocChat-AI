"""
api.py
------
FastAPI backend for DocChat AI.

Endpoints:
  GET  /           — health check
  POST /ask        — document Q&A
  POST /predict    — single comment toxicity detection
  POST /batch_predict — multiple comments at once

Usage:
    uv run uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import time
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from utils.model_utils import (
    load_model,
    generate_answer,
    build_qa_prompt,
    build_toxic_prompt,
    parse_toxic_output,
)

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI(
    title="DocChat AI",
    description="Document Q&A and Toxic Comment Detection via fine-tuned LLM (LoRA)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Lazy model loading — loaded on first request, not at startup
# This avoids crashing if weights aren't ready yet
# ---------------------------------------------------------------------------
_qa_model = None
_qa_tokenizer = None
_tox_model = None
_tox_tokenizer = None


def get_qa_model():
    global _qa_model, _qa_tokenizer
    if _qa_model is None:
        _qa_model, _qa_tokenizer = load_model("qa")
    return _qa_model, _qa_tokenizer


def get_tox_model():
    global _tox_model, _tox_tokenizer
    if _tox_model is None:
        _tox_model, _tox_tokenizer = load_model("toxic")
    return _tox_model, _tox_tokenizer


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class AskRequest(BaseModel):
    document: str = Field(..., min_length=20, description="The source document text")
    question: str = Field(..., min_length=3, description="Question about the document")
    max_tokens: Optional[int] = Field(default=256, ge=50, le=512)


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool       # True if answer was found in document
    latency_ms: float


class PredictRequest(BaseModel):
    comment: str = Field(..., min_length=1, description="Comment to classify")


class PredictResponse(BaseModel):
    comment: str
    label: str           # toxic | borderline | safe
    category: str
    explanation: str
    confidence: float
    latency_ms: float


class BatchPredictRequest(BaseModel):
    comments: List[str] = Field(..., min_items=1, max_items=20)


class BatchPredictResponse(BaseModel):
    results: List[PredictResponse]
    total_latency_ms: float
    count: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/")
def health_check():
    """Health check — confirms the API is running."""
    return {
        "status": "ok",
        "service": "DocChat AI",
        "version": "1.0.0",
        "endpoints": ["/ask", "/predict", "/batch_predict"],
    }


@app.post("/ask", response_model=AskResponse)
def ask_document(req: AskRequest):
    """
    Document Q&A endpoint.
    Answers questions strictly from the provided document.
    If the answer is not in the document, returns a clear 'not mentioned' response.
    """
    # Input validation
    if len(req.document.strip()) < 20:
        raise HTTPException(status_code=400, detail="Document is too short. Please provide a meaningful document.")
    if len(req.question.strip()) < 3:
        raise HTTPException(status_code=400, detail="Question is too short.")

    # Truncate very long documents to avoid OOM
    doc = req.document.strip()
    if len(doc) > 4000:
        doc = doc[:4000]
        print(f"[/ask] Document truncated to 4000 chars to prevent OOM.")

    start = time.time()
    model, tokenizer = get_qa_model()

    prompt = build_qa_prompt(doc, req.question)
    answer = generate_answer(model, tokenizer, prompt, max_new_tokens=req.max_tokens)

    latency = round((time.time() - start) * 1000, 1)

    # Determine if answer is grounded or "not found"
    not_found_phrases = [
        "not mentioned", "not in the document", "not provided",
        "cannot find", "does not mention", "no information",
    ]
    grounded = not any(p in answer.lower() for p in not_found_phrases)

    return AskResponse(
        question=req.question,
        answer=answer if answer else "Unable to generate an answer. Please try rephrasing.",
        grounded=grounded,
        latency_ms=latency,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_toxicity(req: PredictRequest):
    """
    Single comment toxicity classification.
    Returns label (toxic/borderline/safe), category, explanation, and confidence.
    """
    comment = req.comment.strip()
    if not comment:
        raise HTTPException(status_code=400, detail="Comment cannot be empty.")

    # Truncate very long comments
    if len(comment) > 1000:
        comment = comment[:1000]

    start = time.time()
    model, tokenizer = get_tox_model()

    prompt = build_toxic_prompt(comment)
    raw_output = generate_answer(model, tokenizer, prompt, max_new_tokens=120, temperature=0.1)
    result = parse_toxic_output(raw_output)

    latency = round((time.time() - start) * 1000, 1)

    return PredictResponse(
        comment=comment,
        label=result["label"],
        category=result["category"],
        explanation=result["explanation"],
        confidence=result["confidence"],
        latency_ms=latency,
    )


@app.post("/batch_predict", response_model=BatchPredictResponse)
def batch_predict_toxicity(req: BatchPredictRequest):
    """
    Batch toxicity classification for multiple comments.
    Useful for moderating large comment sets.
    Max: 20 comments per request.
    """
    if not req.comments:
        raise HTTPException(status_code=400, detail="No comments provided.")

    batch_start = time.time()
    results = []

    for comment in req.comments:
        comment = comment.strip()
        if not comment:
            continue  # Skip empty strings silently

        start = time.time()
        model, tokenizer = get_tox_model()
        prompt = build_toxic_prompt(comment)
        raw_output = generate_answer(model, tokenizer, prompt, max_new_tokens=120, temperature=0.1)
        result = parse_toxic_output(raw_output)
        latency = round((time.time() - start) * 1000, 1)

        results.append(
            PredictResponse(
                comment=comment[:200],   # Truncate for response readability
                label=result["label"],
                category=result["category"],
                explanation=result["explanation"],
                confidence=result["confidence"],
                latency_ms=latency,
            )
        )

    total_latency = round((time.time() - batch_start) * 1000, 1)

    return BatchPredictResponse(
        results=results,
        total_latency_ms=total_latency,
        count=len(results),
    )
