"""
Task 2 — Step 2: Knowledge Base Construction
Fetches Turkish Wikipedia history articles, chunks them, embeds them,
and stores in ChromaDB vector database.
"""

import os
import sys
import json
import time
from langchain_community.document_loaders import PyPDFDirectoryLoader
from tqdm import tqdm
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def load_pdf_books():
    """Load PDF history books from the configured directory."""
    print("\n" + "=" * 60)
    print("LOADING PDF HISTORY BOOKS")
    print("=" * 60)
    
    if not os.path.exists(config.BOOKS_DIR):
        print(f"ERROR: Directory not found: {config.BOOKS_DIR}")
        return []

    print(f"Scanning directory: {config.BOOKS_DIR} ...")
    loader = PyPDFDirectoryLoader(config.BOOKS_DIR)
    
    # This might take a bit for large PDFs
    print("Extracting text from PDFs (this may take a few minutes)...")
    docs = loader.load()
    print(f"  Extracted {len(docs)} pages in total.")

    # Group pages by book to match the 'articles' structure
    books_dict = {}
    for doc in docs:
        source_path = doc.metadata.get("source", "unknown_book")
        title = os.path.basename(source_path)
        
        if title not in books_dict:
            books_dict[title] = {
                "title": title,
                "text": "",
                "length": 0,
                "url": source_path
            }
            
        books_dict[title]["text"] += doc.page_content + "\n"

    books = list(books_dict.values())
    
    for b in books:
        b["length"] = len(b["text"])
        print(f"  ✓ {b['title']}: {b['length']:,} characters")

    total_chars = sum(b["length"] for b in books)
    print(f"\nSuccessfully loaded: {len(books)} books")
    print(f"Total text: {total_chars:,} characters ({total_chars/1000:.0f}K)")

    return books


def chunk_articles(articles):
    """Split articles into chunks using RecursiveCharacterTextSplitter."""
    print("\n" + "=" * 60)
    print("CHUNKING ARTICLES")
    print("=" * 60)
    print(f"  Chunk size: {config.CHUNK_SIZE} chars")
    print(f"  Overlap: {config.CHUNK_OVERLAP} chars")
    print(f"  Separators: {config.SEPARATORS}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=config.SEPARATORS,
        length_function=len,
    )

    documents = []
    chunk_stats = {"total": 0, "per_article": {}}

    for article in articles:
        # Create LangChain Documents with metadata
        chunks = text_splitter.split_text(article["text"])

        for i, chunk_text in enumerate(chunks):
            doc = Document(
                page_content=chunk_text,
                metadata={
                    "source": article["title"],
                    "url": article.get("url", ""),
                    "chunk_index": i,
                    "total_chunks": len(chunks),
                },
            )
            documents.append(doc)

        chunk_stats["per_article"][article["title"]] = len(chunks)
        chunk_stats["total"] += len(chunks)

    print(f"\n  Total chunks created: {chunk_stats['total']}")
    print(f"  Avg chunks per article: {chunk_stats['total'] / len(articles):.1f}")

    # Chunk size distribution
    chunk_lengths = [len(d.page_content) for d in documents]
    print(f"  Avg chunk length: {sum(chunk_lengths) / len(chunk_lengths):.0f} chars")
    print(f"  Min chunk length: {min(chunk_lengths)} chars")
    print(f"  Max chunk length: {max(chunk_lengths)} chars")

    return documents, chunk_stats


def create_vector_database(documents):
    """Create ChromaDB vector database with multilingual embeddings."""
    print("\n" + "=" * 60)
    print("CREATING VECTOR DATABASE")
    print("=" * 60)
    print(f"  Embedding model: {config.EMBEDDING_MODEL}")
    print(f"  Collection name: {config.COLLECTION_NAME}")
    print(f"  Database path: {config.CHROMA_DIR}")

    # Initialize embedding model
    print("\nLoading embedding model (this may take a minute)...")
    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": config.EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True},  # For cosine similarity
    )
    print("  Embedding model loaded!")

    # Create ChromaDB vector store
    print(f"\nEmbedding {len(documents)} chunks and storing in ChromaDB...")
    print("  This may take several minutes depending on the number of chunks...")

    # Process in batches to avoid memory issues
    batch_size = 100
    vectorstore = None

    for i in tqdm(range(0, len(documents), batch_size), desc="Embedding batches"):
        batch = documents[i : i + batch_size]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                collection_name=config.COLLECTION_NAME,
                persist_directory=config.CHROMA_DIR,
            )
        else:
            vectorstore.add_documents(batch)

    print(f"\n  Vector database created with {len(documents)} chunks!")
    print(f"  Persisted to: {config.CHROMA_DIR}")

    return vectorstore, embeddings


def test_retrieval(vectorstore):
    """Test retrieval with sample queries."""
    print("\n" + "=" * 60)
    print("TESTING RETRIEVAL")
    print("=" * 60)

    test_queries = [
        "Osmanlı İmparatorluğu ne zaman kuruldu?",
        "Atatürk devrimleri nelerdir?",
        "İstanbul'un fethi hangi yılda gerçekleşti?",
        "Kurtuluş Savaşı'nın önemi nedir?",
        "Tanzimat Fermanı ne zaman ilan edildi?",
    ]

    for query in test_queries:
        print(f"\nQuery: {query}")
        results = vectorstore.similarity_search(query, k=3)
        for j, doc in enumerate(results):
            print(f"  [{j+1}] ({doc.metadata.get('source', 'unknown')})")
            print(f"      {doc.page_content[:150]}...")

    return True


def main():
    print("=" * 60)
    print("TASK 2 — KNOWLEDGE BASE CONSTRUCTION")
    print("=" * 60)

    # Step 1: Load PDF History Books
    articles = load_pdf_books()

    if not articles:
        print("ERROR: No books were loaded. Check history_books directory.")
        sys.exit(1)

    # Step 3: Chunk articles
    documents, chunk_stats = chunk_articles(articles)

    # Step 4: Create vector database
    vectorstore, embeddings = create_vector_database(documents)

    # Step 5: Test retrieval
    test_retrieval(vectorstore)

    # Save knowledge base stats
    kb_stats = {
        "num_books": len(articles),
        "books": [
            {"title": a["title"], "length": a["length"]} for a in articles
        ],
        "total_characters": sum(a["length"] for a in articles),
        "chunking": {
            "strategy": "RecursiveCharacterTextSplitter",
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "separators": config.SEPARATORS,
            "total_chunks": chunk_stats["total"],
            "chunks_per_article": chunk_stats["per_article"],
        },
        "embedding_model": config.EMBEDDING_MODEL,
        "vector_database": "ChromaDB",
        "collection_name": config.COLLECTION_NAME,
    }

    stats_path = os.path.join(config.RESULTS_DIR, "knowledge_base_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(kb_stats, f, ensure_ascii=False, indent=2)
    print(f"\nKB stats saved to: {stats_path}")

    print("\n✅ Knowledge base construction complete!")
    print(f"   {len(articles)} books → {chunk_stats['total']} chunks → ChromaDB")


if __name__ == "__main__":
    main()
