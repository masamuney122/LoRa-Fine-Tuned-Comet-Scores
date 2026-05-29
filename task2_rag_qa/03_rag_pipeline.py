"""
Task 2 — Step 3: RAG Pipeline Implementation
Implements the RAG-based QA system using semantic retrieval + Qwen 2.5 7B.
"""

import os
import sys
import json
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


class RAGPipeline:
    """RAG-based Question Answering system for Turkish History."""

    def __init__(self, use_lora_adapter=False):
        """
        Initialize the RAG pipeline.

        Args:
            use_lora_adapter: If True, load LoRA adapter from Task 1 on top of base model.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.tokenizer = None
        self.vectorstore = None
        self.use_lora_adapter = use_lora_adapter

    def load_llm(self):
        """Load the LLM (Qwen 2.5 7B Instruct) with 4-bit quantization."""
        print("Loading LLM...")
        compute_dtype = getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE)
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=config.LOAD_IN_4BIT,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_use_double_quant=config.BNB_4BIT_USE_DOUBLE_QUANT,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.MODEL_NAME, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            config.MODEL_NAME,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )

        # Optionally load LoRA adapter from Task 1
        if self.use_lora_adapter and os.path.exists(config.TASK1_ADAPTER_DIR):
            print(f"  Loading LoRA adapter from: {config.TASK1_ADAPTER_DIR}")
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model,
                config.TASK1_ADAPTER_DIR,
                torch_dtype=torch.float16,
            )

        self.model.eval()
        print("  LLM loaded!")

    def load_vectorstore(self):
        """Load the ChromaDB vector store."""
        print("Loading vector store...")
        embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            model_kwargs={"device": config.EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vectorstore = Chroma(
            collection_name=config.COLLECTION_NAME,
            persist_directory=config.CHROMA_DIR,
            embedding_function=embeddings,
        )
        count = self.vectorstore._collection.count()
        print(f"  Vector store loaded with {count} chunks!")

    def retrieve_context(self, query, top_k=None):
        """
        Retrieve relevant context chunks from the vector database.

        Args:
            query: The question text to search for.
            top_k: Number of chunks to retrieve.

        Returns:
            List of (text, metadata) tuples.
        """
        if top_k is None:
            top_k = config.TOP_K

        results = self.vectorstore.similarity_search_with_score(query, k=top_k)

        context_chunks = []
        for doc, score in results:
            context_chunks.append({
                "text": doc.page_content,
                "source": doc.metadata.get("source", "unknown"),
                "score": float(score),
            })

        return context_chunks

    def generate_answer(self, question, options_text, context=None, mode="rag"):
        """
        Generate an answer using the LLM.

        Args:
            question: The question text.
            options_text: Formatted options string (A) ... B) ... etc.)
            context: Retrieved context chunks (for RAG mode).
            mode: "rag" or "zero_shot"

        Returns:
            The predicted answer letter (A, B, C, D, or E).
        """
        if mode == "rag" and context:
            # Combine context chunks
            context_text = "\n\n".join(
                [f"[{c['source']}]: {c['text']}" for c in context]
            )
            system_prompt = config.RAG_SYSTEM_PROMPT
            user_prompt = config.RAG_USER_PROMPT.format(
                context=context_text,
                question=question,
                options=options_text,
            )
        else:
            system_prompt = config.ZERO_SHOT_SYSTEM_PROMPT
            user_prompt = config.ZERO_SHOT_USER_PROMPT.format(
                question=question,
                options=options_text,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        input_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                temperature=config.TEMPERATURE,
                do_sample=config.DO_SAMPLE,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        # Parse the answer letter from the response
        predicted_answer = self._parse_answer(response)
        return predicted_answer, response

    def _parse_answer(self, response):
        """Extract the answer letter (A-E) from the model's response."""
        response = response.strip().upper()

        # Direct single letter
        if response in ["A", "B", "C", "D", "E"]:
            return response

        # Starts with letter followed by ) or .
        match = re.match(r'^([A-E])[)\.\s:]', response)
        if match:
            return match.group(1)

        # "Answer is X" pattern
        match = re.search(r'(?:cevap|answer|doğru\s+cevap|yanıt)\s*(?::|is|=)?\s*([A-E])', response, re.IGNORECASE)
        if match:
            return match.group(1).upper()

        # Just find the first A-E letter in response
        match = re.search(r'\b([A-E])\b', response)
        if match:
            return match.group(1)

        # Last resort: first character
        if response and response[0] in "ABCDE":
            return response[0]

        return "X"  # Could not parse

    def answer_question(self, question_data, mode="rag"):
        """
        Answer a single question in either RAG or zero-shot mode.

        Args:
            question_data: Dict with 'question', 'options_text', 'answer', 'choices'
            mode: "rag" or "zero_shot"

        Returns:
            Dict with prediction info.
        """
        question = question_data["question"]
        options_text = question_data["options_text"]
        correct_answer = question_data["answer"]

        context = None
        if mode == "rag":
            context = self.retrieve_context(question)

        predicted, raw_response = self.generate_answer(
            question, options_text, context=context, mode=mode
        )

        is_correct = predicted == correct_answer.upper()

        result = {
            "question": question,
            "correct_answer": correct_answer,
            "predicted_answer": predicted,
            "is_correct": is_correct,
            "raw_response": raw_response,
            "mode": mode,
        }

        if context:
            result["retrieved_context"] = [
                {"source": c["source"], "score": c["score"], "text": c["text"][:200]}
                for c in context
            ]

        return result
