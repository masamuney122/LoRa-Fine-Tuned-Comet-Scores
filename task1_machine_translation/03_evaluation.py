"""
Task 1 — Step 3: Evaluation
Evaluates translation quality using COMET metric.
Compares zero-shot (base model) vs LoRA fine-tuned model.
"""

import os
import sys
import json
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from comet import download_model, load_from_checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def load_base_model_and_tokenizer():
    """Load the base model with 4-bit quantization."""
    compute_dtype = getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=config.LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=config.BNB_4BIT_USE_DOUBLE_QUANT,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # Left padding for generation

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    model.eval()
    return model, tokenizer


def load_finetuned_model(base_model):
    """Load LoRA adapter on top of the base model."""
    model = PeftModel.from_pretrained(
        base_model,
        config.ADAPTER_DIR,
        torch_dtype=torch.float16,
    )
    model.eval()
    return model


def generate_translation(model, tokenizer, source_text, direction):
    """Generate translation for a single source text."""
    if direction == "en-tr":
        system_prompt = config.SYSTEM_PROMPT_EN_TR
        user_prompt = config.USER_PROMPT_EN_TR.format(text=source_text)
    else:
        system_prompt = config.SYSTEM_PROMPT_TR_EN
        user_prompt = config.USER_PROMPT_TR_EN.format(text=source_text)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            do_sample=config.DO_SAMPLE,
            repetition_penalty=config.REPETITION_PENALTY,
            pad_token_id=tokenizer.pad_token_id,
        )

    # Decode only the generated tokens (skip the input)
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    translation = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return translation


def evaluate_translations(model, tokenizer, test_data, model_name="model"):
    """Generate translations for all test examples."""
    print(f"\nGenerating translations with {model_name}...")
    translations = []

    for i, example in enumerate(tqdm(test_data, desc=f"Translating ({model_name})")):
        try:
            translation = generate_translation(
                model, tokenizer, example["source"], example["direction"]
            )
        except Exception as e:
            print(f"  Warning: Error on example {i}: {e}")
            translation = ""

        translations.append({
            "direction": example["direction"],
            "source": example["source"],
            "reference": example["reference"],
            "translation": translation,
        })

        # Clear GPU cache periodically
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

    return translations


def compute_comet_scores(translations, model_name="model"):
    """Compute COMET scores for translations."""
    print(f"\nComputing COMET scores for {model_name}...")

    # Download COMET model
    comet_model_path = download_model(config.COMET_MODEL)
    comet_model = load_from_checkpoint(comet_model_path)

    results = {}

    for direction in ["en-tr", "tr-en"]:
        dir_translations = [t for t in translations if t["direction"] == direction]
        if not dir_translations:
            continue

        # Prepare data for COMET
        comet_data = [
            {
                "src": t["source"],
                "mt": t["translation"],
                "ref": t["reference"],
            }
            for t in dir_translations
            if t["translation"]  # Skip empty translations
        ]

        if not comet_data:
            print(f"  No valid translations for {direction}")
            results[direction] = {"system_score": 0.0, "num_samples": 0}
            continue

        # Compute scores
        comet_output = comet_model.predict(
            comet_data,
            batch_size=config.COMET_BATCH_SIZE,
            gpus=config.COMET_GPUS,
        )

        system_score = comet_output.system_score
        segment_scores = comet_output.scores

        results[direction] = {
            "system_score": float(system_score),
            "num_samples": len(comet_data),
            "avg_segment_score": float(sum(segment_scores) / len(segment_scores)),
            "min_score": float(min(segment_scores)),
            "max_score": float(max(segment_scores)),
        }

        print(f"  {direction}: COMET = {system_score:.4f} ({len(comet_data)} samples)")

    return results


def main():
    print("=" * 60)
    print("TASK 1 — EVALUATION (COMET)")
    print("=" * 60)

    # Load test data
    test_path = os.path.join(config.DATA_DIR, "test_data.json")
    with open(test_path, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"\nLoaded {len(test_data)} test examples")

    en_tr_count = sum(1 for t in test_data if t["direction"] == "en-tr")
    tr_en_count = sum(1 for t in test_data if t["direction"] == "tr-en")
    print(f"  EN→TR: {en_tr_count}")
    print(f"  TR→EN: {tr_en_count}")

    # --------------------------------------------------------
    # 1. Evaluate BASE MODEL (zero-shot)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATING BASE MODEL (ZERO-SHOT)")
    print("=" * 60)

    base_model, tokenizer = load_base_model_and_tokenizer()
    base_translations = evaluate_translations(
        base_model, tokenizer, test_data, model_name="Base (Zero-shot)"
    )
    base_comet = compute_comet_scores(base_translations, model_name="Base (Zero-shot)")

    # Save base translations
    base_trans_path = os.path.join(config.RESULTS_DIR, "base_translations.json")
    with open(base_trans_path, "w", encoding="utf-8") as f:
        json.dump(base_translations, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------
    # 2. Evaluate FINE-TUNED MODEL (LoRA)
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("EVALUATING FINE-TUNED MODEL (LoRA)")
    print("=" * 60)

    # Load LoRA adapter on top of base model
    finetuned_model = load_finetuned_model(base_model)
    ft_translations = evaluate_translations(
        finetuned_model, tokenizer, test_data, model_name="LoRA Fine-tuned"
    )
    ft_comet = compute_comet_scores(ft_translations, model_name="LoRA Fine-tuned")

    # Save fine-tuned translations
    ft_trans_path = os.path.join(config.RESULTS_DIR, "finetuned_translations.json")
    with open(ft_trans_path, "w", encoding="utf-8") as f:
        json.dump(ft_translations, f, ensure_ascii=False, indent=2)

    # --------------------------------------------------------
    # 3. Comparison
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("RESULTS COMPARISON")
    print("=" * 60)

    comparison = {
        "base_model": {
            "name": f"{config.MODEL_NAME} (Zero-shot)",
            "comet_scores": base_comet,
        },
        "finetuned_model": {
            "name": f"{config.MODEL_NAME} + LoRA",
            "comet_scores": ft_comet,
        },
        "comparison": {},
    }

    print(f"\n{'Direction':<12} {'Base (Zero-shot)':<20} {'LoRA Fine-tuned':<20} {'Improvement':<15}")
    print("-" * 67)

    for direction in ["en-tr", "tr-en"]:
        base_score = base_comet.get(direction, {}).get("system_score", 0.0)
        ft_score = ft_comet.get(direction, {}).get("system_score", 0.0)
        improvement = ft_score - base_score

        print(f"{direction:<12} {base_score:<20.4f} {ft_score:<20.4f} {improvement:+.4f}")

        comparison["comparison"][direction] = {
            "base_score": base_score,
            "finetuned_score": ft_score,
            "improvement": improvement,
            "improvement_pct": (improvement / max(abs(base_score), 1e-6)) * 100,
        }

    # Overall
    base_avg = sum(
        base_comet.get(d, {}).get("system_score", 0.0) for d in ["en-tr", "tr-en"]
    ) / 2
    ft_avg = sum(
        ft_comet.get(d, {}).get("system_score", 0.0) for d in ["en-tr", "tr-en"]
    ) / 2
    overall_imp = ft_avg - base_avg

    print("-" * 67)
    print(f"{'Average':<12} {base_avg:<20.4f} {ft_avg:<20.4f} {overall_imp:+.4f}")

    comparison["comparison"]["average"] = {
        "base_score": base_avg,
        "finetuned_score": ft_avg,
        "improvement": overall_imp,
    }

    # Sample translations for qualitative analysis
    print("\n" + "=" * 60)
    print("SAMPLE TRANSLATIONS")
    print("=" * 60)

    samples = []
    for direction in ["en-tr", "tr-en"]:
        dir_base = [t for t in base_translations if t["direction"] == direction][:3]
        dir_ft = [t for t in ft_translations if t["direction"] == direction][:3]

        for b, f in zip(dir_base, dir_ft):
            sample = {
                "direction": direction,
                "source": b["source"],
                "reference": b["reference"],
                "base_translation": b["translation"],
                "finetuned_translation": f["translation"],
            }
            samples.append(sample)

            print(f"\n[{direction}]")
            print(f"  Source:      {b['source'][:100]}")
            print(f"  Reference:   {b['reference'][:100]}")
            print(f"  Base:        {b['translation'][:100]}")
            print(f"  Fine-tuned:  {f['translation'][:100]}")

    comparison["sample_translations"] = samples

    # Save results
    results_path = os.path.join(config.RESULTS_DIR, "evaluation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\n\nResults saved to: {results_path}")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
