"""
Task 2 — Step 1: Dataset Preparation
Loads TurkishMMLU and filters for History questions only.
"""

import os
import sys
import json
from datasets import load_dataset
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def main():
    print("=" * 60)
    print("TASK 2 — DATASET PREPARATION")
    print("TurkishMMLU — History Questions")
    print("=" * 60)

    # Load TurkishMMLU dataset
    print("\nLoading TurkishMMLU dataset (History subset)...")
    dataset = load_dataset(config.TURKISHMMLU_DATASET, "History")
    print(f"Dataset loaded! Splits: {list(dataset.keys())}")

    # Explore the dataset structure
    sample = dataset[list(dataset.keys())[0]][0]
    print(f"\nDataset columns: {list(sample.keys())}")
    print(f"Sample entry: {json.dumps(sample, ensure_ascii=False, indent=2)[:500]}")

    # Identify the subject/category column
    # TurkishMMLU typically has: question, choices, answer, subject, etc.
    all_data = []
    for split_name in dataset.keys():
        for example in dataset[split_name]:
            example["_split"] = split_name
            all_data.append(example)

    print(f"\nTotal examples across all splits: {len(all_data)}")

    # Find the column that indicates subject
    # Try common column names
    subject_col = None
    for col_name in ["subject", "category", "topic", "Subject", "Category"]:
        if col_name in all_data[0]:
            subject_col = col_name
            break

    if subject_col is None:
        # If no direct subject column, print all columns to debug
        print(f"\nAvailable columns: {list(all_data[0].keys())}")
        print("Searching for history-related content...")
        # Try to find by examining column values
        for key in all_data[0].keys():
            values = set()
            for ex in all_data[:100]:
                val = str(ex.get(key, ""))
                if len(val) < 50:  # Only short values are likely categories
                    values.add(val)
            if len(values) < 20:  # Likely a category column
                print(f"  Column '{key}': {values}")
                if any("istori" in v.lower() or "tarih" in v.lower() for v in values):
                    subject_col = key
                    break

    print(f"\nSubject column identified: '{subject_col}'")

    # List all subjects
    if subject_col:
        subjects = set(ex[subject_col] for ex in all_data)
        print(f"\nAll subjects ({len(subjects)}):")
        for s in sorted(subjects):
            count = sum(1 for ex in all_data if ex[subject_col] == s)
            marker = " ◄ HISTORY" if "istori" in s.lower() or "tarih" in s.lower() else ""
            print(f"  {s}: {count} questions{marker}")

    # Filter for History
    print("\n" + "-" * 40)
    print("Filtering for History questions...")

    history_data = []
    for ex in all_data:
        if subject_col:
            subject = str(ex.get(subject_col, "")).lower()
            if "histori" in subject or "history" in subject or "tarih" in subject:
                history_data.append(ex)
        else:
            # Fallback: include all if we can't determine subject
            history_data.append(ex)

    print(f"History questions found: {len(history_data)}")

    if not history_data:
        print("WARNING: No history questions found with exact match.")
        print("Trying broader search...")
        for ex in all_data:
            for val in ex.values():
                val_str = str(val).lower()
                if "tarih" in val_str or "history" in val_str:
                    history_data.append(ex)
                    break

        # Remove duplicates
        seen = set()
        unique_history = []
        for ex in history_data:
            key = str(ex.get("question", ex.get("soru", str(ex))))
            if key not in seen:
                seen.add(key)
                unique_history.append(ex)
        history_data = unique_history
        print(f"History questions after broader search: {len(history_data)}")

    # Standardize format
    print("\nStandardizing question format...")
    formatted_questions = []

    for ex in history_data:
        # Try to extract standard fields
        question = ex.get("question", ex.get("soru", ""))

        # Handle choices — could be list or individual columns
        choices = ex.get("choices", ex.get("options", None))
        if choices is None:
            # Try individual option columns
            choices = []
            for opt_key in ["A", "B", "C", "D", "E", "option_a", "option_b",
                           "option_c", "option_d", "option_e"]:
                if opt_key in ex and ex[opt_key]:
                    choices.append(str(ex[opt_key]))

        if isinstance(choices, str):
            choices = choices.split("\n")

        answer = ex.get("answer", ex.get("correct_answer", ex.get("cevap", "")))
        answer = str(answer).strip()

        # Map numeric answers to letters if needed
        if answer.isdigit():
            idx = int(answer)
            if 0 <= idx < 5:
                answer = chr(ord("A") + idx)

        formatted_questions.append({
            "question": str(question),
            "choices": list(choices) if choices else [],
            "answer": answer,
            "subject": ex.get(subject_col, "History") if subject_col else "History",
            "split": ex.get("_split", "unknown"),
        })

    # Create options text for each question
    for q in formatted_questions:
        options_text = ""
        labels = ["A", "B", "C", "D", "E"]
        for i, choice in enumerate(q["choices"]):
            if i < len(labels):
                options_text += f"{labels[i]}) {choice}\n"
        q["options_text"] = options_text.strip()

    print(f"Formatted {len(formatted_questions)} history questions")

    # Save formatted data
    output_path = os.path.join(config.DATA_DIR, "history_questions.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(formatted_questions, f, ensure_ascii=False, indent=2)
    print(f"\nHistory questions saved to: {output_path}")

    # Print statistics
    print("\n" + "=" * 60)
    print("DATASET STATISTICS")
    print("=" * 60)
    print(f"Total history questions: {len(formatted_questions)}")

    answer_dist = {}
    for q in formatted_questions:
        a = q["answer"]
        answer_dist[a] = answer_dist.get(a, 0) + 1
    print(f"\nAnswer distribution:")
    for a, c in sorted(answer_dist.items()):
        print(f"  {a}: {c} ({100*c/len(formatted_questions):.1f}%)")

    # Print sample questions
    print("\n" + "=" * 60)
    print("SAMPLE QUESTIONS")
    print("=" * 60)
    for i, q in enumerate(formatted_questions[:3]):
        print(f"\n--- Question {i+1} ---")
        print(f"Q: {q['question'][:200]}")
        print(f"Options: {q['options_text'][:200]}")
        print(f"Answer: {q['answer']}")

    # Save stats
    stats = {
        "total_dataset_size": len(all_data),
        "history_questions": len(formatted_questions),
        "answer_distribution": answer_dist,
        "subject_column": subject_col,
        "dataset_source": config.TURKISHMMLU_DATASET,
    }
    stats_path = os.path.join(config.DATA_DIR, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\nStats saved to: {stats_path}")
    print("\n✅ Dataset preparation complete!")


if __name__ == "__main__":
    main()
