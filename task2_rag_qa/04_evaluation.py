"""
Task 2 — Step 4: Evaluation
Evaluates Zero-shot vs RAG-enhanced performance on TurkishMMLU History questions.
"""

import os
import sys
import json
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
import importlib
rag_module = importlib.import_module("03_rag_pipeline")
RAGPipeline = rag_module.RAGPipeline


def evaluate(pipeline, questions, mode="rag"):
    """
    Evaluate the pipeline on all questions.

    Args:
        pipeline: RAGPipeline instance
        questions: List of question dicts
        mode: "rag" or "zero_shot"

    Returns:
        results: List of per-question results
        accuracy: Overall accuracy
    """
    results = []
    correct = 0
    total = 0
    unparsed = 0

    for i, q in enumerate(tqdm(questions, desc=f"Evaluating ({mode})")):
        try:
            result = pipeline.answer_question(q, mode=mode)
            results.append(result)

            if result["is_correct"]:
                correct += 1
            if result["predicted_answer"] == "X":
                unparsed += 1
            total += 1
        except Exception as e:
            print(f"  Error on question {i}: {e}")
            results.append({
                "question": q["question"],
                "correct_answer": q["answer"],
                "predicted_answer": "X",
                "is_correct": False,
                "error": str(e),
                "mode": mode,
            })
            total += 1

        # Clear GPU cache periodically
        if (i + 1) % 20 == 0:
            torch.cuda.empty_cache()

    accuracy = correct / total if total > 0 else 0.0

    print(f"\n  {mode.upper()} Results:")
    print(f"    Correct: {correct}/{total}")
    print(f"    Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"    Unparsed: {unparsed}")

    return results, accuracy


def main():
    print("=" * 60)
    print("TASK 2 — EVALUATION")
    print("Zero-shot vs RAG-enhanced Performance")
    print("=" * 60)

    # Load history questions
    questions_path = os.path.join(config.DATA_DIR, "history_questions.json")
    with open(questions_path, "r", encoding="utf-8") as f:
        questions = json.load(f)
    print(f"\nLoaded {len(questions)} history questions")

    # Initialize RAG pipeline
    print("\n" + "-" * 40)
    print("Initializing RAG Pipeline...")
    pipeline = RAGPipeline(use_lora_adapter=False)
    pipeline.load_llm()
    pipeline.load_vectorstore()

    # --------------------------------------------------------
    # 1. Zero-shot evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("ZERO-SHOT EVALUATION")
    print("=" * 60)

    zs_results, zs_accuracy = evaluate(pipeline, questions, mode="zero_shot")

    # Save zero-shot results
    zs_path = os.path.join(config.RESULTS_DIR, "zero_shot_results.json")
    with open(zs_path, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": zs_accuracy,
            "total_questions": len(questions),
            "correct": sum(1 for r in zs_results if r.get("is_correct")),
            "results": zs_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"  Zero-shot results saved to: {zs_path}")

    # --------------------------------------------------------
    # 2. RAG-enhanced evaluation
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("RAG-ENHANCED EVALUATION")
    print("=" * 60)

    rag_results, rag_accuracy = evaluate(pipeline, questions, mode="rag")

    # Save RAG results
    rag_path = os.path.join(config.RESULTS_DIR, "rag_results.json")
    with open(rag_path, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": rag_accuracy,
            "total_questions": len(questions),
            "correct": sum(1 for r in rag_results if r.get("is_correct")),
            "results": rag_results,
        }, f, ensure_ascii=False, indent=2)
    print(f"  RAG results saved to: {rag_path}")

    # --------------------------------------------------------
    # 3. Comparison
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("COMPARISON: ZERO-SHOT vs RAG")
    print("=" * 60)

    improvement = rag_accuracy - zs_accuracy
    zs_correct = sum(1 for r in zs_results if r.get("is_correct"))
    rag_correct = sum(1 for r in rag_results if r.get("is_correct"))

    print(f"\n{'Metric':<25} {'Zero-shot':<15} {'RAG':<15} {'Δ':<10}")
    print("-" * 65)
    print(f"{'Accuracy':<25} {zs_accuracy:<15.4f} {rag_accuracy:<15.4f} {improvement:+.4f}")
    print(f"{'Correct / Total':<25} {f'{zs_correct}/{len(questions)}':<15} {f'{rag_correct}/{len(questions)}':<15}")
    print(f"{'Accuracy %':<25} {f'{zs_accuracy*100:.1f}%':<15} {f'{rag_accuracy*100:.1f}%':<15} {f'{improvement*100:+.1f}%':<10}")

    # Per-question analysis: questions that RAG helped vs hurt
    rag_helped = 0
    rag_hurt = 0
    both_correct = 0
    both_wrong = 0

    for zs, rag in zip(zs_results, rag_results):
        zs_c = zs.get("is_correct", False)
        rag_c = rag.get("is_correct", False)
        if zs_c and rag_c:
            both_correct += 1
        elif not zs_c and rag_c:
            rag_helped += 1
        elif zs_c and not rag_c:
            rag_hurt += 1
        else:
            both_wrong += 1

    print(f"\n{'Analysis':<30} {'Count':<10}")
    print("-" * 40)
    print(f"{'Both correct':<30} {both_correct:<10}")
    print(f"{'RAG helped (wrong→correct)':<30} {rag_helped:<10}")
    print(f"{'RAG hurt (correct→wrong)':<30} {rag_hurt:<10}")
    print(f"{'Both wrong':<30} {both_wrong:<10}")

    # Sample comparisons
    print("\n" + "=" * 60)
    print("SAMPLE COMPARISONS")
    print("=" * 60)

    # Show examples where RAG helped
    helped_examples = [
        (zs, rag)
        for zs, rag in zip(zs_results, rag_results)
        if not zs.get("is_correct") and rag.get("is_correct")
    ][:3]

    if helped_examples:
        print("\n--- RAG HELPED (wrong → correct) ---")
        for zs, rag in helped_examples:
            print(f"\nQ: {zs['question'][:150]}...")
            print(f"  Correct: {zs['correct_answer']}")
            print(f"  Zero-shot: {zs['predicted_answer']} (wrong)")
            print(f"  RAG: {rag['predicted_answer']} (correct)")
            if rag.get("retrieved_context"):
                print(f"  Context source: {rag['retrieved_context'][0]['source']}")

    # Show examples where RAG hurt
    hurt_examples = [
        (zs, rag)
        for zs, rag in zip(zs_results, rag_results)
        if zs.get("is_correct") and not rag.get("is_correct")
    ][:3]

    if hurt_examples:
        print("\n--- RAG HURT (correct → wrong) ---")
        for zs, rag in hurt_examples:
            print(f"\nQ: {zs['question'][:150]}...")
            print(f"  Correct: {zs['correct_answer']}")
            print(f"  Zero-shot: {zs['predicted_answer']} (correct)")
            print(f"  RAG: {rag['predicted_answer']} (wrong)")

    # --------------------------------------------------------
    # Save final comparison
    # --------------------------------------------------------
    comparison = {
        "zero_shot": {
            "accuracy": zs_accuracy,
            "correct": zs_correct,
            "total": len(questions),
        },
        "rag": {
            "accuracy": rag_accuracy,
            "correct": rag_correct,
            "total": len(questions),
        },
        "improvement": {
            "absolute": improvement,
            "percentage": improvement * 100,
        },
        "analysis": {
            "both_correct": both_correct,
            "rag_helped": rag_helped,
            "rag_hurt": rag_hurt,
            "both_wrong": both_wrong,
        },
        "config": {
            "model": config.MODEL_NAME,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
            "vector_db": "ChromaDB",
        },
    }

    comp_path = os.path.join(config.RESULTS_DIR, "comparison_results.json")
    with open(comp_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\n\nComparison results saved to: {comp_path}")

    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
