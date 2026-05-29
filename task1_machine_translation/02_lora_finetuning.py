"""
Task 1 — Step 2: LoRA Fine-Tuning
QLoRA fine-tuning of Qwen 2.5 7B Instruct for machine translation.
Optimized for NVIDIA RTX 3060 Ti (8GB VRAM).
"""

import os
import sys
import json
import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer, SFTConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def get_quantization_config():
    """Create BitsAndBytes quantization config for 4-bit QLoRA."""
    compute_dtype = getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE)
    return BitsAndBytesConfig(
        load_in_4bit=config.LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=config.BNB_4BIT_USE_DOUBLE_QUANT,
    )


def get_lora_config():
    """Create LoRA configuration."""
    return LoraConfig(
        r=config.LORA_R,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=config.LORA_TARGET_MODULES,
        bias=config.LORA_BIAS,
        task_type=TaskType.CAUSAL_LM,
    )


def print_trainable_parameters(model):
    """Print the number of trainable parameters."""
    trainable = 0
    total = 0
    for _, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
    pct = 100 * trainable / total
    print(f"  Total parameters:     {total:>15,}")
    print(f"  Trainable parameters: {trainable:>15,}")
    print(f"  Trainable %:          {pct:>14.4f}%")
    return {"total": total, "trainable": trainable, "percentage": pct}


def main():
    print("=" * 60)
    print("TASK 1 — LoRA FINE-TUNING")
    print(f"Model: {config.MODEL_NAME}")
    print(f"GPU: {config.HARDWARE_INFO['gpu']} ({config.HARDWARE_INFO['vram']})")
    print("=" * 60)

    # Check GPU
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available. This script requires a GPU.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"\nDetected GPU: {gpu_name}")
    print(f"GPU Memory: {gpu_mem:.1f} GB")

    # --------------------------------------------------------
    # Load preprocessed dataset
    # --------------------------------------------------------
    print("\n" + "-" * 40)
    print("Loading preprocessed dataset...")
    dataset_path = os.path.join(config.DATA_DIR, "processed_dataset")
    dataset = load_from_disk(dataset_path)
    print(f"  Train: {len(dataset['train'])} examples")
    print(f"  Validation: {len(dataset['validation'])} examples")

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # Right padding for training
    print(f"  Tokenizer loaded: {config.MODEL_NAME}")

    # --------------------------------------------------------
    # Load model with quantization
    # --------------------------------------------------------
    print("\nLoading model with 4-bit quantization...")
    print("  This may take a few minutes...")
    bnb_config = get_quantization_config()

    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=config.GRADIENT_CHECKPOINTING,
    )
    print("  Model loaded and prepared for QLoRA training.")

    # --------------------------------------------------------
    # Apply LoRA
    # --------------------------------------------------------
    print("\nApplying LoRA configuration...")
    lora_config = get_lora_config()
    model = get_peft_model(model, lora_config)

    print("\nLoRA Configuration:")
    print(f"  Rank (r):          {config.LORA_R}")
    print(f"  Alpha:             {config.LORA_ALPHA}")
    print(f"  Dropout:           {config.LORA_DROPOUT}")
    print(f"  Target modules:    {config.LORA_TARGET_MODULES}")
    print(f"  Bias:              {config.LORA_BIAS}")

    print("\nParameter Summary:")
    param_info = print_trainable_parameters(model)

    # --------------------------------------------------------
    # Training arguments
    # --------------------------------------------------------
    print("\nConfiguring training...")
    training_args = SFTConfig(
        output_dir=config.OUTPUT_DIR,
        per_device_train_batch_size=config.PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=config.PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=config.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=config.LEARNING_RATE,
        num_train_epochs=config.NUM_TRAIN_EPOCHS,
        max_grad_norm=config.MAX_GRAD_NORM,
        warmup_ratio=config.WARMUP_RATIO,
        weight_decay=config.WEIGHT_DECAY,
        lr_scheduler_type=config.LR_SCHEDULER_TYPE,
        logging_steps=config.LOGGING_STEPS,
        save_strategy=config.SAVE_STRATEGY,
        eval_strategy=config.EVAL_STRATEGY,
        fp16=config.FP16,
        bf16=config.BF16,
        gradient_checkpointing=config.GRADIENT_CHECKPOINTING,
        optim=config.OPTIM,
        group_by_length=config.GROUP_BY_LENGTH,
        report_to="none",          # Disable wandb/tensorboard
        save_total_limit=2,        # Keep only last 2 checkpoints
        load_best_model_at_end=False,
        dataloader_pin_memory=False,
        max_length=config.MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
    )

    print(f"\nTraining Configuration:")
    print(f"  Batch size:              {config.PER_DEVICE_TRAIN_BATCH_SIZE}")
    print(f"  Gradient accumulation:   {config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Effective batch size:    {config.PER_DEVICE_TRAIN_BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Learning rate:           {config.LEARNING_RATE}")
    print(f"  Epochs:                  {config.NUM_TRAIN_EPOCHS}")
    print(f"  Max seq length:          {config.MAX_SEQ_LENGTH}")
    print(f"  Optimizer:               {config.OPTIM}")
    print(f"  Gradient checkpointing:  {config.GRADIENT_CHECKPOINTING}")
    print(f"  FP16:                    {config.FP16}")

    # --------------------------------------------------------
    # Create trainer
    # --------------------------------------------------------
    print("\nInitializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------
    print("\n" + "=" * 60)
    print("STARTING TRAINING...")
    print("=" * 60)

    # Clear GPU cache before training
    torch.cuda.empty_cache()

    train_result = trainer.train()

    # Print training results
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Total steps:         {train_result.global_step}")
    print(f"  Training loss:       {train_result.training_loss:.4f}")
    metrics = train_result.metrics
    print(f"  Train runtime:       {metrics.get('train_runtime', 0):.1f}s")
    print(f"  Samples/second:      {metrics.get('train_samples_per_second', 0):.2f}")

    # --------------------------------------------------------
    # Save LoRA adapter
    # --------------------------------------------------------
    print(f"\nSaving LoRA adapter to: {config.ADAPTER_DIR}")
    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)
    print("  LoRA adapter saved!")

    # Save training info
    training_info = {
        "model": config.MODEL_NAME,
        "lora_config": {
            "r": config.LORA_R,
            "alpha": config.LORA_ALPHA,
            "dropout": config.LORA_DROPOUT,
            "target_modules": config.LORA_TARGET_MODULES,
            "bias": config.LORA_BIAS,
        },
        "training_config": {
            "batch_size": config.PER_DEVICE_TRAIN_BATCH_SIZE,
            "gradient_accumulation": config.GRADIENT_ACCUMULATION_STEPS,
            "effective_batch_size": config.PER_DEVICE_TRAIN_BATCH_SIZE * config.GRADIENT_ACCUMULATION_STEPS,
            "learning_rate": config.LEARNING_RATE,
            "epochs": config.NUM_TRAIN_EPOCHS,
            "max_seq_length": config.MAX_SEQ_LENGTH,
            "optimizer": config.OPTIM,
            "fp16": config.FP16,
            "gradient_checkpointing": config.GRADIENT_CHECKPOINTING,
        },
        "quantization": {
            "load_in_4bit": config.LOAD_IN_4BIT,
            "compute_dtype": config.BNB_4BIT_COMPUTE_DTYPE,
            "quant_type": config.BNB_4BIT_QUANT_TYPE,
            "double_quant": config.BNB_4BIT_USE_DOUBLE_QUANT,
        },
        "parameters": param_info,
        "hardware": config.HARDWARE_INFO,
        "training_results": {
            "global_step": train_result.global_step,
            "training_loss": train_result.training_loss,
            "runtime_seconds": metrics.get("train_runtime", 0),
            "samples_per_second": metrics.get("train_samples_per_second", 0),
        },
    }

    info_path = os.path.join(config.RESULTS_DIR, "training_info.json")
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(training_info, f, indent=2)
    print(f"  Training info saved to: {info_path}")

    print("\n✅ Fine-tuning complete!")
    print(f"   Adapter saved at: {config.ADAPTER_DIR}")


if __name__ == "__main__":
    main()
