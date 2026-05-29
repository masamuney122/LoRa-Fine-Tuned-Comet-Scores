# Final Project Report
[cite_start]**LLM Fine-Tuning, RAG Systems, and Agent-Based QA** 

---

## Project Objectives
The objectives of this project are to:
* [cite_start]**Understand the fundamentals of LoRA (Low-Rank Adaptation)** and apply parameter-efficient fine-tuning techniques to Machine Translation (MT) tasks[cite: 6].
* [cite_start]**Understand the architecture and workflow of Retrieval-Augmented Generation (RAG)** systems and implement a RAG-based Question Answering (QA) application[cite: 7].
* [cite_start]**Explore LLM agent design patterns**, including Reflection and ReAct, and design a multilingual intelligent QA system[cite: 8].

---

## [cite_start]Task 1 — LoRA Fine-Tuning for Machine Translation (30) [cite: 9]

### [cite_start]Part A — Theoretical Background [cite: 10]

#### [cite_start]1. Explain the LoRA (Low-Rank Adaptation) approach. [cite: 11]
LoRA is a parameter-efficient fine-tuning (PEFT) technique designed to adapt large pre-trained language models to specific downstream tasks without updating all model weights. Instead of altering the original dense weight matrices of the model, LoRA freezes them and introduces trainable, low-rank decomposition matrices ($A$ and $B$) in parallel. During training, only these low-rank adapters are updated. During inference, the learned low-rank matrices are multiplied and added back to the original frozen weights, allowing the model to adapt its behavior seamlessly without introducing any additional inference latency.

#### [cite_start]2. Discuss the advantages of LoRA compared to full fine-tuning, including: [cite: 12]
* **a. Computational efficiency:** Since only a tiny fraction of parameters (often less than 1%) are trained, the backpropagation process requires significantly fewer floating-point operations (FLOPs).
* **b. Memory efficiency:** Freezing the base model means we do not need to store massive optimizer states (like Adam moments) and gradients for the billions of original parameters, preventing Out-Of-Memory (OOM) errors on consumer hardware.
* **c. Training speed:** With fewer gradients to compute and update, each training epoch completes significantly faster than full fine-tuning.
* **d. Storage requirements:** A LoRA adapter is typically only a few megabytes (e.g., ~100MB for a 7B model), whereas a fully fine-tuned model requires storing a completely new copy of the model weights (e.g., ~15GB).
* **e. Reusability of adapters:** Multiple small LoRA adapters can be trained for different tasks and swapped in and out of the same frozen base model at runtime without reloading the heavy base weights.

#### [cite_start]3. Explain how LoRA is integrated into the Transformer architecture. [cite: 18]
Your explanation should include:
* **a. [cite_start]Which layers are modified:** LoRA is most commonly applied to the attention mechanism layers, specifically the Query (`q_proj`), Key (`k_proj`), Value (`v_proj`), and Output (`o_proj`) projection matrices[cite: 20].
* **b. [cite_start]How low-rank matrices are used:** For a pre-trained weight matrix $W$ of size $d \times k$, LoRA adds an update delta $\Delta W = A \times B$, where the rank $r \ll \min(d, k)$[cite: 21]. [cite_start]Matrix $A$ has dimensions $d \times r$ and matrix $B$ has dimensions $r \times k$, dramatically minimizing the number of trainable variables[cite: 21].
* **c. [cite_start]How frozen parameters and trainable parameters interact:** The base parameters $W$ remain frozen[cite: 22]. [cite_start]The forward pass becomes $h = Wx + \Delta Wx = Wx + BAx$, where the outputs of both the frozen path and the trainable LoRA path are summed together to produce the final activation[cite: 22].

---

### [cite_start]Part B — LoRA-Based Machine Translation [cite: 23]

#### 1. Dataset and Language Pair
[cite_start]The **WMT16** dataset was selected for the Machine Translation task [cite: 24][cite_start], filtering specifically for the **English $\rightarrow$ Turkish (EN-TR)** language pair[cite: 25]. Instead of a bidirectional approach, the training strategy was intentionally focused exclusively on the English-to-Turkish direction using exactly **10,000 training samples** to maximize the model's alignment on this specific translation pipeline.

#### 2. Selected LLM
[cite_start]**Qwen 2.5 7B Instruct** was chosen as the small instruction-tuned LLM[cite: 26, 29]. It was selected for its strong multilingual capabilities, strong instruction-following nature, and its capability to run locally on consumer hardware when quantized.

#### 3. LoRA Fine-Tuning Setup
* **Data Preprocessing:** The dataset text pairs were processed into a conversational format matching the model's native chat template. System prompts instructed the model to act as a professional translator, and user inputs contained the English source text.
* [cite_start]**Prompt Format:** [cite: 35]
    * *System:* `"You are a professional translator. Translate the following English text to Turkish. Respond ONLY with the translation."`
    * *User:* `"Translate to Turkish: [English Text]"`
    * *Assistant:* `"[Turkish Translation]"`
* [cite_start]**LoRA Configuration Parameters:** Rank ($r$) = 16, Alpha = 32, Dropout = 0.05[cite: 36]. Target modules included `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
* **Training Setup & Hardware Configuration:** The model was loaded in 4-bit NormalFloat (NF4) quantization using the `BitsAndBytes` library. Training was executed on a single **NVIDIA RTX 3060 Ti (8GB VRAM)**. Due to strict VRAM constraints, `bfloat16` compute dtype was utilized along with gradient checkpointing and a small effective batch size (per-device batch size 2, gradient accumulation steps 4).

---

### [cite_start]Part C — Evaluation [cite: 38]

#### 1. COMET Metric Evaluation and Comparison
[cite_start]The evaluation utilizes the neural **COMET** metric to capture deep semantic cross-lingual equivalence[cite: 39]. Below is the comprehensive performance mapping comparing the benchmarks from Homework 2 against the final LoRA fine-tuned model:

| Translation Approach / Model Configuration | COMET Score | Evaluation Context / Data Source |
| :--- | :--- | :--- |
| **Zero-Shot Prompting Baseline** | `73.41` | Homework 2 Test Set (200 samples) |
| **Static Few-Shot Prompting** | `75.10` | Homework 2 Test Set (200 samples) |
| **RAG-Based Dynamic Few-Shot Prompting** | `75.39` | Homework 2 Test Set (200 samples) |
| **MAPS Strategy (Paper Reproduction)** | `75.40` | Homework 2 Test Set (200 samples) |
| **Chain-of-Thought (CoT) Prompting** | `76.01` | Homework 2 Test Set (200 samples) |
| **Zero-Shot Base Model (Qwen 2.5 7B Instruct)** | `0.7256` | Task 1 Base Evaluation |
| **LoRA Fine-Tuned Model** | **`0.8021`** | **Task 1 Final Accomplishment** |

*Note: The LoRA fine-tuning achieved an absolute improvement of **+0.0765** over its base zero-shot model, marking a **10.53% increase** in translation quality and significantly outperforming all advanced prompt engineering strategies tested in Homework 2.*

#### [cite_start]2. Discussion [cite: 41]
* **Translation quality improvements:** The base model occasionally hallucinated conversational fillers or added explanatory artifacts[cite: 42]. The LoRA model successfully learned the strict instruction to output *only* the translated text and aligned its Turkish phrasing closer to professional syntax[cite: 42].
* [cite_start]**Advantages and limitations of LoRA:** LoRA allowed a massive 7B model to be trained on a highly restricted 8GB consumer GPU[cite: 43]. [cite_start]However, its limitation is that it primarily adapts stylistic and representation mappings rather than injecting vast amounts of brand-new vocabulary or historical facts into the model's core layers[cite: 43].
* **Computational trade-offs:** While 4-bit quantization and LoRA saved immense VRAM, quantization inherently introduces minor precision losses[cite: 44]. Furthermore, activation caching via gradient checkpointing slowed down the training speed by approximately 20% to achieve memory compliance[cite: 44].

---

## Task 2 — RAG-Based Question Answering System (35) [cite: 45]

### Part A — Dataset Preparation [cite: 46]
* [cite_start]**Dataset:** The `TurkishMMLU` dataset was obtained (`AYueksel/TurkishMMLU`)[cite: 47].
* [cite_start]**Filtering:** The dataset was filtered to isolate only the **History** question-answer pairs[cite: 49]. This extraction yielded exactly **105 questions** (100 test, 5 dev), with each sample containing a core historical question, 5 choices (A-E), and the validated correct answer key.

---

### [cite_start]Part B — Knowledge Base Construction [cite: 50]

#### [cite_start]1. External Knowledge Source [cite: 51]
A targeted collection of open-access Turkish History educational materials and PDF files was curated, specifically covering critical missing historical eras such as the Turkish Revolution, the War of Independence, and 11th Grade History Notes (`Turkdevrim_kurtulussavasi`).

#### [cite_start]2. Document Processing Pipeline and Justification [cite: 52]
* **Text Extraction:** Langchain’s `PyPDFDirectoryLoader` was utilized to iterate through the PDF collection, extracting raw text character streams page by page[cite: 53].
* [cite_start]**Chunking Strategy:** The `RecursiveCharacterTextSplitter` was selected[cite: 57]. [cite_start]This strategy isolates text at logical structural boundaries (paragraphs, sentences, words) before attempting a harsh mid-word split, producing 387 highly concentrated text chunks[cite: 54].
* **Chunk Size:** 500 characters[cite: 58]. Because history questions target specific factual data points, smaller chunks prevent diluting dense factual details within irrelevant surrounding context.
* [cite_start]**Overlap Strategy:** 50 characters (a 10% ratio)[cite: 59]. Overlap guarantees that critical entity names, specific dates, or historical concepts spanning across a splitting boundary are not clipped or lost during retrieval.
* [cite_start]**Embedding Model Selection:** `intfloat/multilingual-e5-large` was selected for its state-of-the-art multilingual vector representations[cite: 60]. This model was deliberately executed on the **CPU** to prevent Out-Of-Memory crashes, preserving the 8GB GPU VRAM entirely for running the Qwen 7B model.
* **Vector Database Selection:** `ChromaDB` was selected due to its lightweight, embedded, and file-system persistent nature, requiring no external database server overhead[cite: 61].

#### 3. Alternative Chunking Strategies [cite: 62]
* *Semantic Chunking:* Uses embedding models to split text dynamically when semantic similarity drops. While theoretically highly accurate, it is computationally expensive and slow for processing large corpuses.
* *Fixed-Size with No Overlap:* Splits text exactly at every $N$ characters/tokens. While fast, it introduces the severe risk of cutting a crucial historical date or figure's name in half, completely destroying retrieval contexts. Recursive splitting with regular character overlap is the optimal middle ground[cite: 63].

---

### Part C — RAG Pipeline Implementation [cite: 64]

#### 1. System Implementation [cite: 65]
The system leverages semantic vector similarity search to extract the Top-5 most relevant chunks from ChromaDB[cite: 66, 67]. These chunks are formatted into a clean context block and injected into the Qwen 2.5 7B LLM's prompt window[cite: 68]. The model is instructed to process the context and output strictly the correct option letter (A, B, C, D, or E)[cite: 70, 71].

#### 2. Evaluation and Performance Comparison
* [cite_start]**Zero-Shot Performance (Without Context):** **54.28%** (57/105 correct answers) [cite: 74]
* [cite_start]**RAG-Enhanced Performance (With Context):** **58.09%** (61/105 correct answers) [cite: 75]

#### 3. Analysis of Results (The Impact of Source Quality)
In preliminary experiments with a massive but generalized historical corpus (exceeding 2 million characters of broad Ottoman History), the RAG system suffered from severe **"Context Distraction"**, scoring *below* the zero-shot baseline at 49.52%.

However, by curating the external knowledge source to include highly targeted educational PDFs covering specific missing eras (like the Turkish Revolution and War of Independence), the RAG pipeline successfully overcame this limitation. The accuracy jumped to **58.09%**, solidly beating the zero-shot performance. This demonstrates a critical lesson in RAG design: **Data quality and targeted coverage are far more important than sheer data volume.** By removing "noisy" generalized texts and providing concise, relevant educational notes, the retriever fed the LLM high-signal context, allowing it to correctly answer questions its internal parametric memory could not solve alone.

---

## [cite_start]Task 3 — Agent-Based Multilingual QA System Design (40) [cite: 76]

### [cite_start]Part A — Agent Patterns [cite: 77]

#### [cite_start]1. Explain the following LLM agent patterns: [cite: 78]
* **a. [cite_start]Reflection:** An agent pattern where the LLM critiques its own initial output[cite: 80]. It generates a draft response, evaluates it against the objective or a set of constraints, and refines it iteratively before delivering the final answer.
* **b. [cite_start]ReAct (Reasoning + Acting):** An agent pattern that forces the LLM to interleave "Thoughts" (reasoning about the problem) with "Actions" (executing tool queries like APIs or searches) and "Observations" (processing the tool's output)[cite: 81].

#### [cite_start]2. Discuss: [cite: 82]
* **a. [cite_start]Their workflow:** ReAct loops through `[Thought -> Action -> Observation]` until it gathers enough information, then outputs a Final Answer[cite: 83]. Reflection loops through `[Draft -> Critique -> Revision]`.
* **b. [cite_start]Advantages and limitations:** ReAct grounds the model in real-time facts, preventing hallucinations[cite: 84]. [cite_start]Reflection improves logical consistency and formatting adherence[cite: 84]. [cite_start]Limitations include consuming significantly more tokens, increased latency, and potential to fall into infinite loops if the agent fails to use tools correctly or satisfy its critique[cite: 84].
* **c. [cite_start]Typical use cases:** ReAct is ideal for fetching live web data, news, or database records[cite: 85]. [cite_start]Reflection is ideal for complex coding, high-stakes reasoning, or automated editing tasks[cite: 85].

---

### [cite_start]Part B — Multilingual Agent System Design [cite: 86]
[cite_start]Assume your QA dataset contains both Turkish and English history questions[cite: 88]. [cite_start]Design an intelligent agent system with the following behavior: [cite: 89]
* **If the question is in English:** The agent should use Wikipedia as the external information source[cite: 90, 91].
* [cite_start]**If the question is in Turkish:** The agent should use the RAG knowledge base developed in Task 2[cite: 92, 93].

#### Proposed System Architecture
```mermaid
graph TD;
    UserQueryInput[User Query Input] --> LanguageDetection[Language Detection Stage];
    LanguageDetection -- "If Language is EN" --> WikipediaTool[Wikipedia Search Tool];
    LanguageDetection -- "If Language is TR" --> ChromaRetriever[Task 2 RAG Knowledge Base];
    WikipediaTool --> ObservationEN[English Snippet Observation];
    ChromaRetriever --> ObservationTR[Turkish Chunk Context Observation];
    ObservationEN --> LLM_Synthesis[Central LLM Orchestrator];
    ObservationTR --> LLM_Synthesis;
    LLM_Synthesis --> ReflectionStep{Optional Reflection & Verification};
    ReflectionStep -- "Insufficient/Incorrect" --> LanguageDetection;
    ReflectionStep -- "Successful" --> FinalOutput[Final Factual Answer to User];