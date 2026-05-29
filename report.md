# Final Project Report
**LLM Fine-Tuning, RAG Systems, and Agent-Based QA**

## Project Objectives
The objectives of this project are to:
*   Understand the fundamentals of LoRA (Low-Rank Adaptation) and apply parameter-efficient fine-tuning techniques to Machine Translation (MT) tasks.
*   Understand the architecture and workflow of Retrieval-Augmented Generation (RAG) systems and implement a RAG-based Question Answering (QA) application.
*   Explore LLM agent design patterns, including Reflection and ReAct, and design a multilingual intelligent QA system.

---

## Task 1 — LoRA Fine-Tuning for Machine Translation (30)

### Part A — Theoretical Background

**1. Explain the LoRA (Low-Rank Adaptation) approach.**
LoRA is a parameter-efficient fine-tuning (PEFT) technique designed to adapt large pre-trained language models to specific downstream tasks without updating all model weights. Instead of altering the original dense weight matrices of the model, LoRA freezes them and introduces trainable, low-rank decomposition matrices (A and B) in parallel. During inference, the learned low-rank matrices are multiplied and added to the original frozen weights, modifying the model's behavior while keeping the number of trainable parameters extremely small.

**2. Discuss the advantages of LoRA compared to full fine-tuning, including:**
*   **a. Computational efficiency:** Since only a tiny fraction of parameters (often less than 1%) are trained, the backpropagation process requires significantly fewer floating-point operations.
*   **b. Memory efficiency:** Freezing the base model means we do not need to store massive optimizer states (like Adam moments) and gradients for the billions of original parameters, preventing Out-Of-Memory (OOM) errors on consumer hardware.
*   **c. Training speed:** With fewer gradients to compute and update, each training epoch completes significantly faster than full fine-tuning.
*   **d. Storage requirements:** A LoRA adapter is typically only a few megabytes (e.g., ~100MB for a 7B model), whereas a fully fine-tuned model requires storing a completely new copy of the model weights (e.g., ~15GB).
*   **e. Reusability of adapters:** Multiple small LoRA adapters can be trained for different tasks and swapped in and out of the same frozen base model at runtime without reloading the heavy base weights.

**3. Explain how LoRA is integrated into the Transformer architecture.**
Your explanation should include:
*   **a. Which layers are modified:** LoRA is most commonly applied to the attention mechanism layers, specifically the Query (`q_proj`), Key (`k_proj`), Value (`v_proj`), and Output (`o_proj`) projection matrices.
*   **b. How low-rank matrices are used:** For a pre-trained weight matrix W, LoRA adds an update delta W = A x B, where A and B are low-rank matrices (controlled by rank r).
*   **c. How frozen parameters and trainable parameters interact:** The base parameters W remain frozen. The forward pass becomes h = Wx + (delta W)x. The outputs of both the frozen path and the trainable LoRA path are summed together to produce the final activation.

---

### Part B — LoRA-Based Machine Translation

**1. Dataset and Language Pair:** 
WMT16 dataset, filtering for the **English → Turkish (EN-TR)** language pair. Instead of a bidirectional approach, the training strategy was intentionally focused exclusively on the **English-to-Turkish** direction using exactly **10,000 training samples** to maximize the model's performance on this specific translation task.

**2. Selected LLM:** 
**Qwen 2.5 7B Instruct**, chosen for its strong multilingual capabilities and instruction-following nature, fitting into consumer hardware when quantized.

**3. LoRA Fine-Tuning Setup:**
*   **Data Preprocessing:** The dataset was processed into a conversational format using the model's chat template. System prompts instructed the model to act as a professional translator, and user prompts contained the English text.
*   **Prompt Format:**
    *   *System:* "You are a professional translator. Translate the following English text to Turkish. Respond ONLY with the translation."
    *   *User:* "Translate to Turkish: [English Text]"
    *   *Assistant:* "[Turkish Translation]"
*   **LoRA Configuration:** Rank ($r$)=16, Alpha=32, Dropout=0.05. Target modules included `q_proj`, `k_proj`, `v_proj`, and `o_proj`.
*   **Training Setup & Hardware:** The model was loaded in 4-bit quantization (NF4) using `BitsAndBytes`. The training was conducted on a single **NVIDIA RTX 3060 Ti (8GB VRAM)**. Due to VRAM constraints, `bfloat16` compute dtype was used along with gradient checkpointing and a small effective batch size (per-device batch size 2, gradient accumulation steps 4).

---

### Part C — Evaluation

**1. COMET Metric Evaluation and Comparison:**
*   **Zero-shot Base Model (Qwen 2.5 7B Instruct):** `0.7256`
*   **LoRA Fine-tuned Model:** `0.8021`
*   **Improvement:** The LoRA fine-tuning achieved an absolute improvement of `+0.076`, which represents a **10.53% increase** in translation quality over the base model.

**2. Discussion:**
*   **Translation quality improvements:** The base model occasionally added explanatory artifacts or hallucinated conversational fillers. The LoRA model learned the strict instruction to output *only* the translated text and aligned its Turkish phrasing closer to professional syntax.
*   **Advantages and limitations of LoRA:** LoRA allowed a massive 7B model to be trained on an 8GB GPU. However, its limitation is that it only adapts the representation mapping rather than injecting vast amounts of new vocabulary knowledge.
*   **Computational trade-offs:** While 4-bit quantization and LoRA saved VRAM, quantization inherently introduces minor precision loss, and gradient checkpointing slows down the training speed by approximately 20% to save memory.

---

## Task 2 — RAG-Based Question Answering System (35)

### Part A — Dataset Preparation
*   **Dataset:** TurkishMMLU (AYueksel/TurkishMMLU).
*   **Filtering:** Filtered specifically for the **History** subset. This yielded exactly **105 questions** (100 test, 5 dev), each containing a question, 5 choices (A-E), and the correct answer.

### Part B — Knowledge Base Construction
**1. External Knowledge Source:** A targeted collection of Turkish History educational PDF materials, specifically covering missing historical eras such as the Turkish Revolution and War of Independence (e.g., "Turkdevrim_kurtulussavasi" and 11th Grade History Notes).

**2. Document Processing Pipeline and Justification:**
*   **Text Extraction:** The `PyPDFDirectoryLoader` from Langchain was used to iterate through the PDF files and extract the raw text page by page.
*   **Chunking strategy:** `RecursiveCharacterTextSplitter`. This attempts to split at logical boundaries (paragraphs, sentences, words) before splitting mid-word, preserving semantic meaning. In total, 387 highly-concentrated text chunks were generated.
*   **Chunk size:** 500 characters. Since history questions are specific, smaller chunks prevent diluting the dense factual context.
*   **Overlap strategy:** 50 characters (10%). Overlap ensures that entities or concepts spanning across a splitting boundary are not lost.
*   **Embedding model:** `intfloat/multilingual-e5-large`. Chosen for its state-of-the-art multilingual performance. It was deliberately run on the **CPU** to prevent Out-Of-Memory crashes, reserving the 8GB GPU VRAM entirely for the Qwen 7B generation model.
*   **Vector database:** `ChromaDB`, selected for its lightweight, local, and file-system persistent nature without requiring a standalone server.

**3. Alternative Chunking Strategies:**
*   *Semantic Chunking:* Uses embedding models to split text when semantic similarity drops. While more accurate than character-based splitting, it is highly computationally expensive and slow for large corpuses.
*   *Fixed-size with no overlap:* Splits exactly at $N$ tokens. Fast, but risks cutting a crucial historical date or name in half, destroying retrieval context. Recursive splitting with overlap is the optimal middle ground.

---

### Part C — RAG Pipeline Implementation
**1. System Implementation:**
The system uses semantic vector similarity search to retrieve the Top-5 most relevant chunks from ChromaDB. These chunks are formatted into a context block and injected into the Qwen 2.5 7B LLM's prompt. The model is instructed to output strictly the correct option letter (A, B, C, D, or E).

**2. Evaluation and Comparison:**
*   **Zero-shot performance:** **54.28%** (57/105 correct)
*   **RAG-enhanced performance:** **58.09%** (61/105 correct)

**3. Analysis of Results (The Impact of Source Quality):** 
In preliminary experiments with a massive but generalized corpus (over 2 million characters of Ottoman History), the RAG system suffered from **"Context Distraction"** and scored *below* the zero-shot baseline (49.52%). 

However, by curating the external knowledge source to include highly targeted educational PDFs covering specific missing eras (like the Turkish Revolution and War of Independence), the RAG pipeline successfully overcame this limitation. The accuracy jumped to **58.09%**, solidly beating the zero-shot performance. This demonstrates a critical lesson in RAG design: **Data quality and targeted coverage are far more important than sheer data volume.** By removing "noisy" generalized texts and providing concise, relevant educational notes, the retriever was able to feed the LLM high-signal context, allowing it to correctly answer questions its internal parametric memory could not solve alone. 

---

## Task 3 — Agent-Based Multilingual QA System Design (40)

### Part A — Agent Patterns

**1. Explain the following LLM agent patterns:**
*   **a. Reflection:** An agent pattern where the LLM critiques its own initial output. It generates a draft response, evaluates it against the goal (or a rubric), and refines it iteratively before delivering the final answer.
*   **b. ReAct (Reasoning + Acting):** An agent pattern that forces the LLM to interleave "Thoughts" (reasoning about what to do) with "Actions" (executing tools like APIs or searches) and "Observations" (reading the tool output).

**2. Discuss:**
*   **a. Their workflow:** ReAct loops through [Thought -> Action -> Observation] until it gathers enough information, then outputs a Final Answer. Reflection loops through [Draft -> Critique -> Revision].
*   **b. Advantages and limitations:** ReAct grounds the model in real-time facts, preventing hallucinations. Reflection improves logical consistency and formatting. Limitations include consuming significantly more tokens, increased latency, and potential to fall into infinite loops if the agent fails to use tools correctly or satisfy its critique.
*   **c. Typical use cases:** ReAct is ideal for fetching live data (e.g., weather, recent news). Reflection is ideal for complex coding, creative writing, or high-stakes reasoning tasks.

---

### Part B — Multilingual Agent System Design

**Assume your QA dataset contains both Turkish and English history questions. Design an intelligent agent system with the following behavior:**
*   **If the question is in English:** The agent should use Wikipedia as the external information source.
*   **If the question is in Turkish:** The agent should use the RAG knowledge base developed in Task 2.

**System Design:**
The system is built around a central LLM orchestrator equipped with language detection capabilities and multiple tools. When a query arrives, the LLM first assesses the language. It then conditionally routes the execution pathway: English queries are directed to a Wikipedia Search Tool for live knowledge retrieval, while Turkish queries are directed to the ChromaDB Vector Retriever built in Task 2 to leverage the localized historical documents. Both pathways culminate in the LLM synthesizing the tool's output into a final, factually grounded response.

---

### Part C — System Architecture and Design Discussion

**Describe the architecture of your proposed system in detail. Your discussion should include:**

**1. Agent Workflow**
*   **Language detection:** The user query is fed to the LLM with a system prompt instructing it to classify the language as "EN" or "TR".
*   **Tool selection:** Based on the classification, the orchestrator invokes either the Wikipedia Search Tool (EN) or the Vector Database Retriever Tool (TR).
*   **Retrieval process:** The selected tool queries its respective data source and returns textual context (top snippets from Wikipedia or top chunks from ChromaDB).
*   **Answer generation:** The context and the original query are passed back to the LLM to synthesize the final answer.
*   **Optional reflection or verification steps:** The LLM does a final pass: "Does this answer fully address the user's question using the retrieved context?" If yes, output to user. If not, retry the query or tool invocation.

**2. Tools and Components**
Explain the role of:
*   **LLM:** The central "brain" orchestrating language classification, routing, reasoning, and text generation.
*   **Retriever:** The retrieval logic that connects queries to the underlying databases and fetches top relevant results.
*   **Embedding model:** Converts TR queries into semantic vectors (`intfloat/multilingual-e5-large`) to perform similarity search.
*   **Vector database:** `ChromaDB`, storing the offline Turkish History chunks.
*   **Wikipedia search tool:** A Python function (using the `wikipedia` library or a search API) that executes live queries for EN questions and fetches page summaries.
*   **Prompt templates:** Define the strict input/output formats for each phase (routing, querying, generating).

**3. Prompt Engineering**
Define and discuss the critical prompts used in the system, such as:
*   **Language detection prompts:** "Analyze the following question. Respond with exactly 'EN' if it is English, or 'TR' if it is Turkish. Question: {query}"
*   **Retrieval prompts:** The implicit instructions and vectorization logic passed to the embedding model, translating the user's natural text into a search space representation.
*   **Answer generation prompts:** "Using the following context, answer the user's question accurately in their language. If the context does not contain the answer, state that you do not know. Context: {context} Question: {query}"

**4. Agent Interaction Design**
Explain:
*   **How the agent interacts with tools:** The agent emits specific action keywords (e.g., `Action: Search Wikipedia, Input: "Ottoman Empire"`). A Python execution environment intercepts this, runs the Python code, and returns the result.
*   **How retrieved information is injected into prompts:** The result of the tool execution is appended to the message history as an `Observation:` string. The LLM reads this observation in the next turn as part of its context window.
*   **How reasoning and acting are coordinated:** The system prompt strictly enforces the ReAct format. The agent must output a `Thought` explaining its logic and intended next step before it is allowed to output an `Action`. After receiving the Observation, it loops back to Thought until it decides it can provide a `Final Answer`.
