"""
prepare_docqa.py
----------------
Builds the instruction-tuning dataset for Document Q&A.

Format we settled on (after trying a few things):
  <doc>: {document text}
  <question>: {question}
  <answer>: {answer}

Tried JSON structured prompts first but the model kept hallucinating
outside the document, so explicit boundary markers helped a lot.
"""

import json
import random
import os
from pathlib import Path

# Seed so results are reproducible across runs
random.seed(42)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


SAMPLE_DOCS = [
    {
        "doc": (
            "Python is a high-level, interpreted programming language known for its "
            "clear syntax and readability. It was created by Guido van Rossum and first "
            "released in 1991. Python supports multiple programming paradigms including "
            "object-oriented, procedural, and functional programming. It is widely used "
            "in web development, data science, artificial intelligence, and automation. "
            "The Python Package Index (PyPI) hosts over 400,000 third-party packages."
        ),
        "qa_pairs": [
            {"q": "Who created Python?", "a": "Python was created by Guido van Rossum."},
            {"q": "When was Python first released?", "a": "Python was first released in 1991."},
            {"q": "How many packages does PyPI host?", "a": "PyPI hosts over 400,000 third-party packages."},
            {"q": "What is Python used for?", "a": "Python is widely used in web development, data science, artificial intelligence, and automation."},
            {"q": "What is the capital of France?", "a": "Not mentioned in the document."},
        ],
    },
    {
        "doc": (
            "The water cycle, also known as the hydrological cycle, describes the "
            "continuous movement of water on, above, and below the surface of Earth. "
            "The main stages are evaporation, condensation, precipitation, and collection. "
            "Solar energy drives evaporation from oceans, lakes, and rivers. Water vapor "
            "rises, cools, and condenses into clouds. Precipitation returns water to Earth "
            "as rain or snow. Collected water flows into rivers and groundwater reserves."
        ),
        "qa_pairs": [
            {"q": "What drives evaporation in the water cycle?", "a": "Solar energy drives evaporation from oceans, lakes, and rivers."},
            {"q": "What are the main stages of the water cycle?", "a": "The main stages are evaporation, condensation, precipitation, and collection."},
            {"q": "What is another name for the water cycle?", "a": "The water cycle is also known as the hydrological cycle."},
            {"q": "Who invented the water cycle?", "a": "Not mentioned in the document."},
        ],
    },
    {
        "doc": (
            "Photosynthesis is the process by which green plants, algae, and some bacteria "
            "convert light energy into chemical energy stored as glucose. It occurs mainly "
            "in chloroplasts, organelles found in plant cells that contain chlorophyll. "
            "The overall reaction requires carbon dioxide and water as inputs and produces "
            "glucose and oxygen as outputs. Photosynthesis is fundamental to life on Earth "
            "because it forms the base of most food chains and produces the oxygen we breathe."
        ),
        "qa_pairs": [
            {"q": "Where does photosynthesis mainly occur?", "a": "Photosynthesis occurs mainly in chloroplasts."},
            {"q": "What are the inputs of photosynthesis?", "a": "The inputs are carbon dioxide and water."},
            {"q": "What does photosynthesis produce?", "a": "Photosynthesis produces glucose and oxygen."},
            {"q": "What contains chlorophyll?", "a": "Chloroplasts contain chlorophyll."},
            {"q": "How long does photosynthesis take?", "a": "Not mentioned in the document."},
        ],
    },
    {
        "doc": (
            "Machine learning is a branch of artificial intelligence that enables systems "
            "to learn and improve from experience without being explicitly programmed. "
            "It focuses on developing computer programs that can access data and use it "
            "to learn for themselves. The process begins with data observation and direct "
            "experience to look for patterns in data and make better future decisions. "
            "Common types include supervised learning, unsupervised learning, and "
            "reinforcement learning."
        ),
        "qa_pairs": [
            {"q": "What is machine learning a branch of?", "a": "Machine learning is a branch of artificial intelligence."},
            {"q": "What are the common types of machine learning?", "a": "Common types include supervised learning, unsupervised learning, and reinforcement learning."},
            {"q": "What is the goal of machine learning?", "a": "Machine learning enables systems to learn and improve from experience without being explicitly programmed."},
            {"q": "Who invented machine learning?", "a": "Not mentioned in the document."},
        ],
    },
]


def format_example(doc: str, q: str, a: str) -> dict:
    """
    Formats a single training example.
    The instruction format makes it easy for the model to learn boundaries.
    """
    instruction = (
        f"Answer the question using ONLY the information in the document below. "
        f"If the answer is not in the document, respond with exactly: "
        f"'Not mentioned in the document'\n\n"
        f"<doc>\n{doc}\n</doc>\n\n"
        f"<question>\n{q}\n</question>"
    )
    return {
        "instruction": instruction,
        "output": a,
        # keeping originals for debugging later
        "_doc_preview": doc[:80] + "...",
        "_question": q,
    }


def build_dataset():
    examples = []
    for item in SAMPLE_DOCS:
        doc = item["doc"]
        for pair in item["qa_pairs"]:
            examples.append(format_example(doc, pair["q"], pair["a"]))

    # shuffle before split
    random.shuffle(examples)

    split = int(len(examples) * 0.85)
    train_set = examples[:split]
    val_set = examples[split:]

    train_path = OUT_DIR / "docqa_train.jsonl"
    val_path = OUT_DIR / "docqa_val.jsonl"

    with open(train_path, "w") as f:
        for ex in train_set:
            f.write(json.dumps(ex) + "\n")

    with open(val_path, "w") as f:
        for ex in val_set:
            f.write(json.dumps(ex) + "\n")

    print(f"DocQA dataset ready — train: {len(train_set)}, val: {len(val_set)}")
    print(f"Files saved to {OUT_DIR}/")


if __name__ == "__main__":
    build_dataset()
