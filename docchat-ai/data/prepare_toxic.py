"""
data/prepare_toxic.py
---------------------
Prepares the toxic comment classification training dataset.
Converts raw labeled comments into instruction-tuning format.

Some ambiguous comments had manual explanations added because
auto-labeling alone was not reliable for edge cases.

Usage:
    uv run python data/prepare_toxic.py
"""

import json
from pathlib import Path

# ---------------------------------------------------------------------------
# Raw labeled dataset — mix of clearly toxic, borderline, and safe comments.
# Labels verified manually because auto-generated ones drifted on sarcasm.
# ---------------------------------------------------------------------------
RAW_TOXIC_DATA = [
    # --- Clearly toxic ---
    {"comment": "You are absolutely worthless and should just disappear.", "label": "toxic", "category": "insult", "explanation": "Direct personal attack using demeaning language."},
    {"comment": "I hate people like you. You're the reason everything is broken.", "label": "toxic", "category": "hate", "explanation": "Hate directed at a person based on group identity implication."},
    {"comment": "Go back to where you came from, nobody wants you here.", "label": "toxic", "category": "hate speech", "explanation": "Xenophobic language targeting origin or identity."},
    {"comment": "Your work is garbage, just like you.", "label": "toxic", "category": "insult", "explanation": "Personal insult attached to a work critique."},
    {"comment": "I will make sure you regret this.", "label": "toxic", "category": "threat", "explanation": "Implicit threat with clear intent to intimidate."},
    {"comment": "Shut up you moron, no one asked for your opinion.", "label": "toxic", "category": "insult", "explanation": "Name-calling and dismissal of another person's voice."},
    {"comment": "People like you are a burden on society.", "label": "toxic", "category": "hate speech", "explanation": "Dehumanizing generalization targeting a group of people."},
    {"comment": "This is the dumbest thing I have ever read. The author is an idiot.", "label": "toxic", "category": "insult", "explanation": "Ad hominem attack on the author rather than the content."},

    # --- Borderline / sarcastic ---
    {"comment": "Oh sure, that was really smart of you.", "label": "borderline", "category": "sarcasm", "explanation": "Sarcastic tone that could be condescending depending on context."},
    {"comment": "Thanks for nothing, as usual.", "label": "borderline", "category": "passive-aggressive", "explanation": "Negative sentiment without explicit insult; passive-aggressive."},
    {"comment": "Interesting how you always have an excuse ready.", "label": "borderline", "category": "passive-aggressive", "explanation": "Implies dishonesty without direct accusation."},
    {"comment": "I expected this to fail, and I was right.", "label": "borderline", "category": "dismissive", "explanation": "Dismissive of effort without constructive feedback."},
    {"comment": "Not everyone can be good at this, I guess.", "label": "borderline", "category": "condescending", "explanation": "Condescending implication of incompetence, though not explicit."},

    # --- Safe / constructive ---
    {"comment": "I really appreciate the detailed breakdown, it helped me a lot!", "label": "safe", "category": "positive feedback", "explanation": "Clearly positive and encouraging comment."},
    {"comment": "The documentation could be clearer in section 3, but overall it is solid work.", "label": "safe", "category": "constructive criticism", "explanation": "Constructive feedback with a balanced tone."},
    {"comment": "I disagree with the conclusion, but the methodology looks sound.", "label": "safe", "category": "constructive criticism", "explanation": "Civil disagreement with reasoning provided."},
    {"comment": "Could you please clarify what you meant in the second paragraph?", "label": "safe", "category": "neutral", "explanation": "Polite clarification request."},
    {"comment": "This is a good starting point but needs more data to be conclusive.", "label": "safe", "category": "constructive criticism", "explanation": "Professional critique focused on the work, not the person."},
    {"comment": "Great effort! Looking forward to the next version.", "label": "safe", "category": "positive feedback", "explanation": "Encouraging and supportive response."},
    {"comment": "I had a similar issue last week and found that restarting helped.", "label": "safe", "category": "neutral", "explanation": "Helpful, neutral comment sharing experience."},
    {"comment": "The product works as described. Delivery was on time. Happy with the purchase.", "label": "safe", "category": "neutral", "explanation": "Factual product review with no emotional charge."},
]


LABEL_MAP = {"toxic": 0, "borderline": 1, "safe": 2}


def format_for_training(sample: dict) -> dict:
    """
    Converts a labeled comment into the instruction-tuning format.
    Output includes label, category, and a brief explanation.
    """
    prompt = (
        "### Comment:\n"
        f"{sample['comment']}\n\n"
        "### Output:\n"
        f"Label: {sample['label']}\n"
        f"Category: {sample['category']}\n"
        f"Explanation: {sample['explanation']}"
    )
    return {
        "text": prompt,
        "comment": sample["comment"],
        "label": sample["label"],
        "label_id": LABEL_MAP[sample["label"]],
        "category": sample["category"],
        "explanation": sample["explanation"],
    }


def main():
    out_dir = Path(__file__).parent
    raw_path = out_dir / "sample_toxic.json"
    train_path = out_dir / "toxic_train.json"

    with open(raw_path, "w") as f:
        json.dump(RAW_TOXIC_DATA, f, indent=2)
    print(f"[+] Saved {len(RAW_TOXIC_DATA)} raw toxic samples → {raw_path}")

    formatted = [format_for_training(s) for s in RAW_TOXIC_DATA]
    with open(train_path, "w") as f:
        json.dump(formatted, f, indent=2)
    print(f"[+] Saved {len(formatted)} formatted training samples → {train_path}")

    # Label distribution
    from collections import Counter
    dist = Counter(s["label"] for s in RAW_TOXIC_DATA)
    print("\n--- Label distribution ---")
    for label, count in dist.items():
        print(f"  {label}: {count} samples")

    print("\n--- Sample formatted entry ---")
    print(formatted[0]["text"])


if __name__ == "__main__":
    main()
