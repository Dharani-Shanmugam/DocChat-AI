"""
data/prepare_qa.py
------------------
Prepares the Document Q&A training dataset.
Format: {"doc": "...", "q": "...", "a": "..."}

Converts raw QA pairs into instruction-formatted prompts
for fine-tuning with LoRA.

Usage:
    uv run python data/prepare_qa.py
"""

import json
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Raw QA pairs — manually curated to avoid hallucinated answers
# In practice, augment this with domain-specific documents
# ---------------------------------------------------------------------------
RAW_QA_DATA = [
    {
        "doc": (
            "Company Leave Policy — Effective January 2024. "
            "All full-time employees are entitled to 18 days of paid annual leave per calendar year. "
            "Part-time employees receive leave on a pro-rata basis. "
            "Leave must be applied at least 5 working days in advance. "
            "Maternity leave is granted for 26 weeks, fully paid for the first 12 weeks. "
            "Paternity leave is 2 weeks, fully paid. "
            "Carry-forward of unused leave is capped at 5 days per year."
        ),
        "q": "How many days of annual leave does a full-time employee get?",
        "a": "A full-time employee is entitled to 18 days of paid annual leave per calendar year.",
    },
    {
        "doc": (
            "Company Leave Policy — Effective January 2024. "
            "All full-time employees are entitled to 18 days of paid annual leave per calendar year. "
            "Part-time employees receive leave on a pro-rata basis. "
            "Leave must be applied at least 5 working days in advance. "
            "Maternity leave is granted for 26 weeks, fully paid for the first 12 weeks. "
            "Paternity leave is 2 weeks, fully paid. "
            "Carry-forward of unused leave is capped at 5 days per year."
        ),
        "q": "How long is paternity leave?",
        "a": "Paternity leave is 2 weeks and is fully paid.",
    },
    {
        "doc": (
            "Company Leave Policy — Effective January 2024. "
            "All full-time employees are entitled to 18 days of paid annual leave per calendar year. "
            "Carry-forward of unused leave is capped at 5 days per year. "
            "Any remaining balance is forfeited."
        ),
        "q": "What is the bonus structure for employees?",
        "a": "This information is not mentioned in the document.",
    },
    {
        "doc": (
            "NovaScan X3 Portable Document Scanner. "
            "Resolution: Up to 600 DPI optical. Scan speed: 8 pages per minute single-sided. "
            "Connectivity: USB-C, Wi-Fi 5, Bluetooth 5.0. Battery: 3200 mAh lithium-ion, "
            "approximately 150 scans per charge. Weight: 380g. "
            "File output formats: PDF, JPEG, PNG, TIFF, searchable PDF with embedded OCR. "
            "Warranty: 2 years limited hardware warranty."
        ),
        "q": "What is the scan speed of the NovaScan X3?",
        "a": "The NovaScan X3 scans at 8 pages per minute for single-sided documents.",
    },
    {
        "doc": (
            "NovaScan X3 Portable Document Scanner. "
            "Resolution: Up to 600 DPI optical. Scan speed: 8 pages per minute single-sided. "
            "Battery: 3200 mAh lithium-ion, approximately 150 scans per charge. Weight: 380g. "
            "Warranty: 2 years limited hardware warranty."
        ),
        "q": "How much does the NovaScan X3 weigh?",
        "a": "The NovaScan X3 weighs 380 grams.",
    },
    {
        "doc": (
            "Climate Research Summary 2010-2023. "
            "Surface temperature warming trend: 0.18 degrees Celsius per decade. "
            "Arctic region experienced anomalies 3.1 times higher than the global average. "
            "Ocean heat content in the upper 700 meters has increased continuously since 2004. "
            "Sea level rise: 3.7mm per year. "
            "CO2 concentrations crossed 420 ppm in May 2023."
        ),
        "q": "What is the global warming trend per decade?",
        "a": "The observed warming trend is 0.18 degrees Celsius per decade.",
    },
    {
        "doc": (
            "Climate Research Summary 2010-2023. "
            "Surface temperature warming trend: 0.18 degrees Celsius per decade. "
            "Sea level rise: 3.7mm per year measured by satellite altimetry. "
            "CO2 concentrations crossed 420 ppm in May 2023."
        ),
        "q": "By how much is sea level rising annually?",
        "a": "Sea level is rising at a mean rate of 3.7mm per year based on satellite altimetry measurements.",
    },
    {
        "doc": (
            "Rental Agreement — Unit 4B, Oakwood Apartments. "
            "Monthly rent: $1,450 due on the 1st of each month. "
            "Security deposit: $2,900 (two months rent). "
            "Lease term: 12 months starting March 1, 2024. "
            "Pet policy: No pets allowed. Subletting requires written landlord approval. "
            "Utilities: Tenant is responsible for electricity and internet. Water is included."
        ),
        "q": "Is subletting allowed?",
        "a": "Subletting requires written approval from the landlord.",
    },
    {
        "doc": (
            "Rental Agreement — Unit 4B, Oakwood Apartments. "
            "Monthly rent: $1,450 due on the 1st of each month. "
            "Security deposit: $2,900 (two months rent). "
            "Pet policy: No pets allowed. "
            "Utilities: Tenant is responsible for electricity and internet. Water is included."
        ),
        "q": "Are pets allowed in the apartment?",
        "a": "No, pets are not allowed according to the rental agreement.",
    },
    {
        "doc": (
            "Rental Agreement — Unit 4B, Oakwood Apartments. "
            "Monthly rent: $1,450 due on the 1st of each month. "
            "Utilities: Tenant is responsible for electricity and internet. Water is included."
        ),
        "q": "Who pays the water bill?",
        "a": "Water is included in the rent — the tenant does not pay a separate water bill.",
    },
]


def format_for_training(sample: dict) -> dict:
    """
    Converts a raw QA dict into the instruction-tuning format
    that TinyLlama / Phi-2 expects.
    """
    prompt = (
        "### Instruction:\n"
        "Answer the question strictly based on the document provided. "
        "If the answer is not in the document, say 'This information is not mentioned in the document.'\n\n"
        f"### Document:\n{sample['doc']}\n\n"
        f"### Question:\n{sample['q']}\n\n"
        "### Answer:\n"
        f"{sample['a']}"
    )
    return {"text": prompt, "doc": sample["doc"], "q": sample["q"], "a": sample["a"]}


def main():
    out_dir = Path(__file__).parent
    raw_path = out_dir / "sample_qa.json"
    train_path = out_dir / "qa_train.json"

    # Save raw data
    with open(raw_path, "w") as f:
        json.dump(RAW_QA_DATA, f, indent=2)
    print(f"[+] Saved {len(RAW_QA_DATA)} raw QA samples → {raw_path}")

    # Save formatted training data
    formatted = [format_for_training(s) for s in RAW_QA_DATA]
    with open(train_path, "w") as f:
        json.dump(formatted, f, indent=2)
    print(f"[+] Saved {len(formatted)} formatted training samples → {train_path}")

    # Quick sanity check
    print("\n--- Sample formatted entry ---")
    print(formatted[0]["text"][:400], "...")


if __name__ == "__main__":
    main()
