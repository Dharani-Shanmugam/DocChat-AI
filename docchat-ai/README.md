# DocChat AI

A locally-running AI pipeline for Document Q&A and Toxic Comment Detection.  
Fine-tuned TinyLlama-1.1B using LoRA — no cloud dependency, no RAG, no vector DB.

---

## What it does

**Document Q&A** — paste any document (report, policy, spec), ask questions.  
The model answers strictly from the document. If the answer isn't there, it says so.

**Toxic Comment Detection** — classifies comments as `toxic`, `borderline`, or `safe`  
with a category label, explanation, and confidence score.

---

## Stack

| Layer | Tool |
|---|---|
| Base model | TinyLlama-1.1B-Chat |
| Fine-tuning | LoRA via PEFT |
| Quantization | bitsandbytes (8-bit, optional) |
| Backend | FastAPI + uvicorn |
| Frontend | Streamlit |
| Package manager | `uv` |
| Evaluation | scikit-learn F1, rouge-score ROUGE-L, bert-score |

---

## Setup

### 1. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Initialize project

```bash
uv init
uv sync
```

### 3. Prepare datasets

```bash
uv run python data/prepare_qa.py
uv run python data/prepare_toxic.py
```

This generates:
- `data/qa_train.json` — instruction-formatted Q&A pairs
- `data/toxic_train.json` — instruction-formatted toxicity samples

---

## Training

```bash
# Train both tasks
uv run python train.py --task both

# Or individually
uv run python train.py --task qa
uv run python train.py --task toxic
```

Training handles:
- GPU detection with automatic CPU fallback
- 8-bit quantization on low-VRAM GPUs (< 10 GB)
- OOM recovery via gradient checkpointing
- Saves LoRA adapter weights to `./weights/qa/` and `./weights/toxic/`

Expected training time:
- GPU (8 GB): ~15–20 min per task
- CPU only: ~2–4 hours per task

---

## Running the backend

```bash
uv run uvicorn api:app --reload --port 8000
```

API docs auto-generated at: http://localhost:8000/docs

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Health check |
| POST | `/ask` | Document Q&A |
| POST | `/predict` | Single comment toxicity |
| POST | `/batch_predict` | Batch toxicity (max 20) |

### Example — Q&A

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "document": "Employees get 18 days annual leave. Paternity leave is 2 weeks.",
    "question": "How long is paternity leave?"
  }'
```

Response:
```json
{
  "question": "How long is paternity leave?",
  "answer": "Paternity leave is 2 weeks.",
  "grounded": true,
  "latency_ms": 1240.5
}
```

### Example — Toxicity

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"comment": "You are absolutely worthless."}'
```

Response:
```json
{
  "comment": "You are absolutely worthless.",
  "label": "toxic",
  "category": "insult",
  "explanation": "Direct demeaning personal attack.",
  "confidence": 0.85,
  "latency_ms": 870.2
}
```

---

## Running the UI

```bash
uv run streamlit run app.py
```

Opens at: http://localhost:8501

---

## Evaluation

```bash
# Fast eval (no model needed — uses fallback classifier)
uv run python evaluate.py --task both

# Full eval with loaded model
uv run python evaluate.py --task both --use_model

# Include BERTScore (slower)
uv run python evaluate.py --task both --use_model --bert
```

Results saved to `eval_results.json`.

---

## Project structure

```
docchat-ai/
├── pyproject.toml          # uv / project config
├── train.py                # LoRA fine-tuning (TinyLlama)
├── api.py                  # FastAPI backend
├── app.py                  # Streamlit UI
├── evaluate.py             # F1, ROUGE-L, BERTScore
├── data/
│   ├── prepare_qa.py       # Q&A dataset builder
│   ├── prepare_toxic.py    # Toxicity dataset builder
│   ├── qa_train.json       # Generated training data
│   └── toxic_train.json    # Generated training data
├── utils/
│   └── model_utils.py      # Shared model loading + inference
└── weights/
    ├── qa/                 # LoRA adapters for Q&A
    └── toxic/              # LoRA adapters for toxicity
```

---

## Design decisions

**Why TinyLlama?** Small enough to run locally on a laptop CPU. Fast enough to fine-tune in a reasonable timeframe. Adequate for instruction-following after LoRA tuning.

**Why LoRA instead of full fine-tuning?** Memory efficiency — only 0.1–1% of parameters are trained. Fine-tuning 1.1B params fully would require 16+ GB VRAM. LoRA works on 4 GB.

**Why no RAG?** The task requires the model to learn answer patterns and refusal behavior (say "not mentioned" when answer is absent). RAG retrieves — LoRA fine-tuning teaches the model *how* to behave.

**Why manual dataset curation?** Auto-generated Q&A pairs had hallucinated answers for some borderline cases. A smaller, verified dataset outperformed a larger noisy one in early tests.
