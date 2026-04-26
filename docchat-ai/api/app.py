"""
app.py  (FastAPI backend)
--------------------------
Routes:
  GET  /           → health check
  POST /ask        → document Q&A
  POST /predict    → single comment toxicity
  POST /batch_predict → multiple comments

Run with:
  uv run uvicorn api.app:app --reload --host 0.0.0.0 --port 8000
"""

import sys
import os
from pathlib import Path

# allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import time

from model.inference import init_model, answer_from_doc, detect_toxicity, batch_predict

# -----------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------
app = FastAPI(
    title="DocChat AI",
    description="Document Q&A + Toxic Comment Detection API",
    version="0.1.0",
)

# Allow Streamlit to call this without CORS issues
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -----------------------------------------------------------------------
# Pydantic models
# -----------------------------------------------------------------------
class DocQARequest(BaseModel):
    document: str = Field(..., min_length=1, description="The source document text")
    question: str = Field(..., min_length=1, description="The question to answer")


class DocQAResponse(BaseModel):
    answer: str
    latency_ms: float


class ToxicRequest(BaseModel):
    comment: str = Field(..., min_length=1, description="Comment to analyze")


class ToxicResponse(BaseModel):
    label: str
    confidence: int
    reason: str
    latency_ms: float


class BatchToxicRequest(BaseModel):
    comments: list[str] = Field(..., min_items=1, max_items=50)


class BatchToxicResponse(BaseModel):
    results: list[dict]
    total_latency_ms: float


# -----------------------------------------------------------------------
# Startup
# -----------------------------------------------------------------------
@app.on_event("startup")
async def startup():
    """Load model (or configure API client) on startup."""
    print("Initializing model...")
    try:
        init_model()
        print("Model ready.")
    except Exception as e:
        print(f"Warning: model init failed: {e}")
        # don't crash the server — let individual routes handle the error


# -----------------------------------------------------------------------
# Routes
# -----------------------------------------------------------------------
@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "DocChat AI",
        "version": "0.1.0",
    }


@app.post("/ask", response_model=DocQAResponse)
def ask_document(req: DocQARequest):
    """
    Answer a question based solely on the provided document.
    If the answer isn't in the document, returns 'Not mentioned in the document'.
    """
    if len(req.document) < 10:
        raise HTTPException(status_code=400, detail="Document is too short.")
    if len(req.question) < 3:
        raise HTTPException(status_code=400, detail="Question is too short.")

    t0 = time.monotonic()
    try:
        answer = answer_from_doc(req.document, req.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    latency = (time.monotonic() - t0) * 1000

    return DocQAResponse(answer=answer, latency_ms=round(latency, 2))


@app.post("/predict", response_model=ToxicResponse)
def predict_toxicity(req: ToxicRequest):
    """
    Classify a single comment.
    Returns label, confidence score, and reason.
    """
    if len(req.comment.strip()) == 0:
        raise HTTPException(status_code=400, detail="Comment cannot be empty.")

    t0 = time.monotonic()
    try:
        result = detect_toxicity(req.comment)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

    latency = (time.monotonic() - t0) * 1000

    return ToxicResponse(
        label=result["label"],
        confidence=result["confidence"],
        reason=result["reason"],
        latency_ms=round(latency, 2),
    )


@app.post("/batch_predict", response_model=BatchToxicResponse)
def batch_predict_toxicity(req: BatchToxicRequest):
    """
    Classify multiple comments in one request.
    Max 50 comments per call to keep latency reasonable.
    """
    t0 = time.monotonic()
    try:
        results = batch_predict(req.comments)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch inference error: {str(e)}")

    total = (time.monotonic() - t0) * 1000

    return BatchToxicResponse(results=results, total_latency_ms=round(total, 2))
