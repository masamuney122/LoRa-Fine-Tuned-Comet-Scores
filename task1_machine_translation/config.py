"""
Task 1 Configuration — LoRA-Based Machine Translation
Optimized for NVIDIA RTX 3060 Ti (8GB VRAM)
"""

import os

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# Model Configuration
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER_DIR = os.path.join(OUTPUT_DIR, "lora_adapter")
MERGED_MODEL_DIR = os.path.join(OUTPUT_DIR, "merged_model")

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME = "wmt16"
DATASET_CONFIG = "tr-en"
MAX_TRAIN_SAMPLES = 10000       # EN→TR only
MAX_EVAL_SAMPLES = 500          # For validation during training
MAX_TEST_SAMPLES = 500          # For COMET evaluation
TRAIN_VAL_SPLIT = 0.95          # 95% train, 5% validation

# ============================================================
# QLoRA / Quantization Configuration
# ============================================================
LOAD_IN_4BIT = True
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"     # bfloat16 for compute
BNB_4BIT_QUANT_TYPE = "nf4"             # NormalFloat4 quantization
BNB_4BIT_USE_DOUBLE_QUANT = True        # Double quantization for extra memory savings

# ============================================================
# LoRA Configuration
# ============================================================
LORA_R = 16                     # Rank — trade-off between capacity and efficiency
LORA_ALPHA = 32                 # Scaling factor (typically 2 × r)
LORA_DROPOUT = 0.05             # Dropout for regularization
LORA_TARGET_MODULES = [         # Attention projection layers
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]
LORA_BIAS = "none"
LORA_TASK_TYPE = "CAUSAL_LM"

# ============================================================
# Training Configuration (optimized for 8GB VRAM)
# ============================================================
PER_DEVICE_TRAIN_BATCH_SIZE = 1
PER_DEVICE_EVAL_BATCH_SIZE = 1
GRADIENT_ACCUMULATION_STEPS = 8     # Effective batch size = 8
LEARNING_RATE = 2e-4
NUM_TRAIN_EPOCHS = 3
MAX_SEQ_LENGTH = 256                # Keep short for memory
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
LR_SCHEDULER_TYPE = "cosine"
LOGGING_STEPS = 50
SAVE_STRATEGY = "epoch"
EVAL_STRATEGY = "epoch"
FP16 = False
BF16 = True                         # RTX 3060 Ti (Ampere) supports bf16
GRADIENT_CHECKPOINTING = True       # Critical for 8GB VRAM
OPTIM = "paged_adamw_8bit"          # Memory-efficient optimizer
MAX_GRAD_NORM = 0.3
GROUP_BY_LENGTH = True              # Group similar-length sequences

# ============================================================
# Generation Configuration (for inference)
# ============================================================
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.1                   # Low temperature for deterministic translation
TOP_P = 0.9
DO_SAMPLE = False                   # Greedy decoding for consistency
REPETITION_PENALTY = 1.1

# ============================================================
# COMET Evaluation
# ============================================================
COMET_MODEL = "Unbabel/wmt22-comet-da"
COMET_BATCH_SIZE = 8
COMET_GPUS = 1

# ============================================================
# Prompt Templates
# ============================================================
SYSTEM_PROMPT_EN_TR = "You are a professional English-to-Turkish translator. Translate the given text accurately and naturally."
SYSTEM_PROMPT_TR_EN = "You are a professional Turkish-to-English translator. Translate the given text accurately and naturally."

USER_PROMPT_EN_TR = "Translate the following English text to Turkish:\n\n{text}"
USER_PROMPT_TR_EN = "Translate the following Turkish text to English:\n\n{text}"

# ============================================================
# Hardware Info (for report)
# ============================================================
HARDWARE_INFO = {
    "gpu": "NVIDIA RTX 3060 Ti",
    "vram": "8 GB",
    "quantization": "QLoRA (4-bit NF4)",
    "precision": "FP16 mixed precision",
}
