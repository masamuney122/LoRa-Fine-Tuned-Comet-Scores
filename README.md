# Final Project: LLM Fine-Tuning, RAG Systems, and Agent-Based QA

## Overview

This project implements two main tasks:
1. **Task 1**: LoRA-based Machine Translation (English ↔ Turkish) using WMT16 dataset
2. **Task 2**: RAG-based Question Answering system for Turkish History using TurkishMMLU

## Hardware Requirements

- **GPU**: NVIDIA RTX 3060 Ti (8GB VRAM) or equivalent
- **RAM**: 16GB+ recommended
- **Storage**: ~20GB for models and data
- **OS**: Windows 10/11

## Setup

### 1. Create Virtual Environment (recommended)
```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note**: Make sure you have CUDA-compatible PyTorch installed. If not:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
> ```

## Running the Project

### Task 1 — LoRA Machine Translation

Run each step sequentially:

```bash
# Step 1: Data Preprocessing (downloads WMT16 EN-TR, formats for training)
python task1_machine_translation/01_data_preprocessing.py

# Step 2: LoRA Fine-Tuning (QLoRA training, ~1-2 hours on RTX 3060 Ti)
python task1_machine_translation/02_lora_finetuning.py

# Step 3: Evaluation (COMET metric, compares zero-shot vs fine-tuned)
python task1_machine_translation/03_evaluation.py
```

### Task 2 — RAG QA System

Run each step sequentially:

```bash
# Step 1: Dataset Preparation (downloads TurkishMMLU, filters History)
python task2_rag_qa/01_dataset_preparation.py

# Step 2: Knowledge Base Construction (fetches Wikipedia, builds ChromaDB)
python task2_rag_qa/02_knowledge_base.py

# Step 3+4: Evaluation (runs zero-shot vs RAG comparison)
python task2_rag_qa/04_evaluation.py
```

## Project Structure

```
Homework-3/
├── requirements.txt                        # Dependencies
├── README.md                               # This file
├── report.md                               # Comprehensive project report
│
├── task1_machine_translation/
│   ├── config.py                           # All configurations
│   ├── 01_data_preprocessing.py            # WMT16 data loading & formatting
│   ├── 02_lora_finetuning.py               # QLoRA fine-tuning
│   ├── 03_evaluation.py                    # COMET evaluation
│   ├── data/                               # (generated) Preprocessed data
│   ├── output/                             # (generated) LoRA adapter
│   └── results/                            # (generated) Evaluation results
│
└── task2_rag_qa/
    ├── config.py                           # All configurations
    ├── 01_dataset_preparation.py           # TurkishMMLU filtering
    ├── 02_knowledge_base.py                # Wikipedia → ChromaDB
    ├── 03_rag_pipeline.py                  # RAG pipeline class
    ├── 04_evaluation.py                    # Zero-shot vs RAG comparison
    ├── data/                               # (generated) History questions
    ├── knowledge_source/                   # (generated) Wikipedia articles
    ├── chroma_db/                          # (generated) Vector database
    └── results/                            # (generated) Evaluation results
```

## Models Used

| Component | Model | Purpose |
|-----------|-------|---------|
| LLM | Qwen/Qwen2.5-7B-Instruct | Translation & QA |
| Embeddings | intfloat/multilingual-e5-large | Semantic retrieval |
| Evaluation | Unbabel/wmt22-comet-da | Translation quality |
| Vector DB | ChromaDB | Chunk storage & retrieval |

## Configuration

All hyperparameters and settings are centralized in `config.py` files within each task directory. Key settings can be adjusted there without modifying the main scripts.
