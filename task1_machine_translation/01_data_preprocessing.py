"""
Task 1 — Step 1: Data Preprocessing
Loads WMT16 EN-TR dataset and formats it for LoRA fine-tuning.
Creates training data for both EN→TR and TR→EN translation directions.
"""

import os
import sys
import json
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm

# Add parent dir for config import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def load_wmt16_data():
    """Load WMT16 Turkish-English translation dataset."""
    print("=" * 60)
    print("Loading WMT16 TR-EN dataset...")
    print("=" * 60)

    dataset = load_dataset(config.DATASET_NAME, config.DATASET_CONFIG)
    print(f"Dataset loaded successfully!")
    print(f"  Train: {len(dataset['train'])} examples")
    print(f"  Validation: {len(dataset['validation'])} examples")
    print(f"  Test: {len(dataset['test'])} examples")

    return dataset


def filter_and_clean(dataset_split, max_samples=None):
    """Filter out empty, too short, or too long sentence pairs."""
    filtered = []
    for example in dataset_split:
        translation = example["translation"]
        en_text = translation["en"].strip()
        tr_text = translation["tr"].strip()

        # Skip empty or very short texts
        if len(en_text) < 5 or len(tr_text) < 5:
            continue
        # Skip very long texts (won't fit in max_seq_length)
        if len(en_text) > 500 or len(tr_text) > 500:
            continue
        # Skip if texts are identical (likely noise)
        if en_text.lower() == tr_text.lower():
            continue

        filtered.append({"en": en_text, "tr": tr_text})

        if max_samples and len(filtered) >= max_samples:
            break

    return filtered


def format_for_training(examples, tokenizer):
    """
    Format examples into chat-template strings for EN→TR translation.
    """
    formatted = []

    # EN→TR direction
    for ex in examples:
        messages = [
            {"role": "system", "content": config.SYSTEM_PROMPT_EN_TR},
            {"role": "user", "content": config.USER_PROMPT_EN_TR.format(text=ex["en"])},
            {"role": "assistant", "content": ex["tr"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        formatted.append({
            "text": text,
            "direction": "en-tr",
            "source": ex["en"],
            "target": ex["tr"],
        })

    return formatted


def format_test_data(examples):
    """Format test data — keep source, reference, and direction info."""
    test_data = []

    # EN→TR test only
    for ex in examples:
        test_data.append({
            "direction": "en-tr",
            "source": ex["en"],
            "reference": ex["tr"],
        })

    return test_data


def main():
    print("=" * 60)
    print("TASK 1 — DATA PREPROCESSING")
    print("=" * 60)

    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"Tokenizer loaded: {config.MODEL_NAME}")
    print(f"Vocab size: {tokenizer.vocab_size}")

    # Load dataset
    dataset = load_wmt16_data()

    # Filter and clean training data
    print(f"\nFiltering training data (max {config.MAX_TRAIN_SAMPLES} samples)...")
    train_examples = filter_and_clean(
        dataset["train"], max_samples=config.MAX_TRAIN_SAMPLES
    )
    print(f"  Filtered training examples: {len(train_examples)}")

    # Filter test data
    print(f"Filtering test data (max {config.MAX_TEST_SAMPLES} samples)...")
    test_examples = filter_and_clean(
        dataset["test"], max_samples=config.MAX_TEST_SAMPLES
    )
    print(f"  Filtered test examples: {len(test_examples)}")

    # Format training data for EN→TR direction
    print("\nFormatting training data for EN→TR direction...")
    train_formatted = format_for_training(train_examples, tokenizer)
    print(f"  Total training instances: {len(train_formatted)}")

    en_tr_count = sum(1 for x in train_formatted if x["direction"] == "en-tr")
    print(f"  EN→TR instances: {en_tr_count}")

    # Split into train and validation
    import random
    random.seed(42)
    random.shuffle(train_formatted)

    split_idx = int(len(train_formatted) * config.TRAIN_VAL_SPLIT)
    train_split = train_formatted[:split_idx]
    val_split = train_formatted[split_idx:]

    print(f"\n  Train split: {len(train_split)} examples")
    print(f"  Validation split: {len(val_split)} examples")

    # Create HuggingFace datasets
    train_dataset = Dataset.from_list([{"text": x["text"]} for x in train_split])
    val_dataset = Dataset.from_list([{"text": x["text"]} for x in val_split])
    dataset_dict = DatasetDict({"train": train_dataset, "validation": val_dataset})

    # Save datasets
    dataset_path = os.path.join(config.DATA_DIR, "processed_dataset")
    dataset_dict.save_to_disk(dataset_path)
    print(f"\nDataset saved to: {dataset_path}")

    # Format and save test data
    print("\nFormatting test data...")
    test_formatted = format_test_data(test_examples)
    test_path = os.path.join(config.DATA_DIR, "test_data.json")
    with open(test_path, "w", encoding="utf-8") as f:
        json.dump(test_formatted, f, ensure_ascii=False, indent=2)
    print(f"Test data saved to: {test_path}")
    print(f"  Total test instances: {len(test_formatted)}")

    # Print sample
    print("\n" + "=" * 60)
    print("SAMPLE TRAINING INSTANCE (EN→TR):")
    print("=" * 60)
    sample_en_tr = next(x for x in train_formatted if x["direction"] == "en-tr")
    print(sample_en_tr["text"][:500])

    # Save preprocessing stats
    stats = {
        "total_raw_train": len(dataset["train"]),
        "total_raw_test": len(dataset["test"]),
        "filtered_train": len(train_examples),
        "filtered_test": len(test_examples),
        "formatted_train": len(train_split),
        "formatted_val": len(val_split),
        "formatted_test": len(test_formatted),
        "en_tr_train": en_tr_count,
        "model": config.MODEL_NAME,
        "max_seq_length": config.MAX_SEQ_LENGTH,
    }
    stats_path = os.path.join(config.DATA_DIR, "preprocessing_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nPreprocessing stats saved to: {stats_path}")

    print("\n✅ Data preprocessing complete!")


if __name__ == "__main__":
    main()
