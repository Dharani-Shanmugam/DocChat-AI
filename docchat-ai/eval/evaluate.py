"""
evaluate.py
-----------
Evaluation suite for both DocQA and Toxic detection.

Metrics:
  - DocQA      → ROUGE-L (measures answer overlap with reference)
  - Toxic      → F1 score, precision, recall per class

Usage:
  uv run python eval/evaluate.py --task docqa
  uv run python eval/evaluate.py --task toxic
  uv run python eval/evaluate.py --task both

Note: These scores are low with a small dataset — expected behavior.
The model is instruction-tuned, not RLHF'd, so exact string matches
will miss paraphrased answers. ROUGE-L gives partial credit.
"""

import sys
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from model.inference import init_model, answer_from_doc, detect_toxicity


# -----------------------------------------------------------------------
# DocQA evaluation — ROUGE-L
# -----------------------------------------------------------------------
def rouge_l(pred: str, ref: str) -> float:
    """
    Computes ROUGE-L (longest common subsequence based F1).
    Simple implementation — avoids dependency on rouge_score for portability.
    """
    pred_tokens = pred.lower().split()
    ref_tokens = ref.lower().split()

    if not pred_tokens or not ref_tokens:
        return 0.0

    # LCS length via DP
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]

    precision = lcs / n if n > 0 else 0.0
    recall = lcs / m if m > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def eval_docqa(val_path: Path) -> dict:
    print("\n--- DocQA Evaluation (ROUGE-L) ---")
    examples = []
    with open(val_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    if not examples:
        print("No examples found.")
        return {}

    scores = []
    for i, ex in enumerate(examples):
        instruction = ex["instruction"]
        reference = ex["output"]

        # Extract doc and question from instruction
        # format: "...\n\n<doc>\n...\n</doc>\n\n<question>\n...\n</question>"
        try:
            doc_part = instruction.split("<doc>")[1].split("</doc>")[0].strip()
            q_part = instruction.split("<question>")[1].split("</question>")[0].strip()
        except IndexError:
            # fallback if format changed
            doc_part = ex.get("_doc_preview", "")
            q_part = ex.get("_question", "")

        prediction = answer_from_doc(doc_part, q_part)
        score = rouge_l(prediction, reference)
        scores.append(score)

        status = "✓" if score > 0.4 else "✗"
        print(f"  [{status}] Q: {q_part[:50]:<50}  ROUGE-L: {score:.3f}")

    avg = sum(scores) / len(scores)
    print(f"\n  Average ROUGE-L: {avg:.3f}  (across {len(scores)} examples)")
    return {"rouge_l": avg, "n": len(scores)}


# -----------------------------------------------------------------------
# Toxic evaluation — F1 / Precision / Recall
# -----------------------------------------------------------------------
def eval_toxic(val_path: Path) -> dict:
    print("\n--- Toxic Classification Evaluation (F1) ---")
    examples = []
    with open(val_path) as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    if not examples:
        print("No examples found.")
        return {}

    y_true = []
    y_pred = []

    for ex in examples:
        true_label = ex.get("_label", "unknown")
        comment = ex.get("_original_comment", "")
        result = detect_toxicity(comment)
        pred_label = result.get("label", "unknown")

        y_true.append(true_label)
        y_pred.append(pred_label)

        match = "✓" if pred_label == true_label else "✗"
        print(f"  [{match}] True: {true_label:<12}  Pred: {pred_label:<12}  "
              f"Conf: {result['confidence']}%")

    # compute per-class metrics
    labels = sorted(set(y_true + y_pred))
    results = {}
    f1_scores = []

    print("\n  Per-class metrics:")
    print(f"  {'Label':<14} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Support':>8}")
    print("  " + "-" * 46)

    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        support = y_true.count(label)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_scores.append(f1)

        print(f"  {label:<14} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f} {support:>8}")
        results[label] = {"precision": prec, "recall": rec, "f1": f1}

    macro_f1 = sum(f1_scores) / len(f1_scores)
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)

    print(f"\n  Macro F1: {macro_f1:.3f}")
    print(f"  Accuracy: {accuracy:.3f}  ({sum(1 for t,p in zip(y_true,y_pred) if t==p)}/{len(y_true)})")

    return {"macro_f1": macro_f1, "accuracy": accuracy, "per_class": results}


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["docqa", "toxic", "both"], default="both")
    args = parser.parse_args()

    print("Initializing model...")
    init_model()

    summary = {}

    if args.task in ("docqa", "both"):
        val_path = Path("data/processed/docqa_val.jsonl")
        if not val_path.exists():
            print(f"DocQA val set not found at {val_path}. Run prepare_docqa.py first.")
        else:
            summary["docqa"] = eval_docqa(val_path)

    if args.task in ("toxic", "both"):
        val_path = Path("data/processed/toxic_val.jsonl")
        if not val_path.exists():
            print(f"Toxic val set not found at {val_path}. Run prepare_toxic.py first.")
        else:
            summary["toxic"] = eval_toxic(val_path)

    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    if "docqa" in summary:
        print(f"  DocQA  ROUGE-L  : {summary['docqa'].get('rouge_l', 0):.3f}")
    if "toxic" in summary:
        print(f"  Toxic  Macro-F1 : {summary['toxic'].get('macro_f1', 0):.3f}")
        print(f"  Toxic  Accuracy : {summary['toxic'].get('accuracy', 0):.3f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
