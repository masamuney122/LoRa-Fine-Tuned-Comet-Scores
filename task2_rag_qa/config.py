"""
Task 2 Configuration — RAG-Based Question Answering System
"""

import os

# ============================================================
# Paths
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge_source")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(KNOWLEDGE_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# LLM Configuration (same model as Task 1)
# ============================================================
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
# Path to LoRA adapter from Task 1 (optional — can use base model too)
TASK1_ADAPTER_DIR = os.path.join(
    os.path.dirname(BASE_DIR), "task1_machine_translation", "output", "lora_adapter"
)

# Quantization (same as Task 1)
LOAD_IN_4BIT = True
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_USE_DOUBLE_QUANT = True

# Generation
MAX_NEW_TOKENS = 64
TEMPERATURE = 0.1
DO_SAMPLE = False

# ============================================================
# TurkishMMLU Dataset
# ============================================================
TURKISHMMLU_DATASET = "AYueksel/TurkishMMLU"
HISTORY_SUBJECT = "History"       # Filter key for history questions

# ============================================================
# Embedding Model
# ============================================================
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
EMBEDDING_DEVICE = "cpu"          # Use CPU to save VRAM for the LLM

# ============================================================
# Chunking Strategy
# ============================================================
CHUNK_SIZE = 500                  # Characters per chunk
CHUNK_OVERLAP = 50                # 10% overlap to prevent boundary info loss
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]  # RecursiveCharacterTextSplitter order

# ============================================================
# Vector Database (ChromaDB)
# ============================================================
COLLECTION_NAME = "turkish_history"
TOP_K = 5                        # Number of chunks to retrieve per query

# ============================================================
# PDF Knowledge Source
# ============================================================
BOOKS_DIR = os.path.join(os.path.dirname(BASE_DIR), "history_books")

# ============================================================
# RAG Prompt Template
# ============================================================
RAG_SYSTEM_PROMPT = """Sen bir Türk tarihi uzmanısın. Sana verilen bağlam bilgisini kullanarak soruyu doğru şekilde cevapla. 
Sadece doğru seçeneğin harfini (A, B, C, D veya E) ver."""

RAG_USER_PROMPT = """Aşağıdaki bağlam bilgisini kullanarak soruyu cevapla.

### Bağlam:
{context}

### Soru:
{question}

### Seçenekler:
{options}

### Cevap (sadece harf):"""

ZERO_SHOT_SYSTEM_PROMPT = """Sen bir Türk tarihi uzmanısın. Soruyu doğru şekilde cevapla.
Sadece doğru seçeneğin harfini (A, B, C, D veya E) ver."""

ZERO_SHOT_USER_PROMPT = """Aşağıdaki soruyu cevapla.

### Soru:
{question}

### Seçenekler:
{options}

### Cevap (sadece harf):"""
