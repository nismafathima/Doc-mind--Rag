# utils/rag_pipeline.py
# Core RAG pipeline: Chunk → Embed → Store → Retrieve

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document
import os


# ── Embedding model (free, local, no API key needed) ──────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    """Load HuggingFace sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def chunk_pages(pages: list[dict], doc_name: str) -> list[Document]:
    """
    Split page texts into smaller chunks with metadata.
    chunk_size=500 chars, overlap=50 chars to preserve context at boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    documents = []
    for page in pages:
        chunks = splitter.split_text(page["text"])
        for i, chunk in enumerate(chunks):
            documents.append(Document(
                page_content=chunk,
                metadata={
                    "doc_name": doc_name,
                    "page": page["page"],
                    "chunk_id": i,
                    "source_type": page.get("source", "digital")
                }
            ))
    return documents


def build_vectorstore(documents: list[Document], embeddings) -> FAISS:
    """Create FAISS vector store from document chunks."""
    vectorstore = FAISS.from_documents(documents, embeddings)
    return vectorstore


def merge_vectorstores(existing: FAISS, new_store: FAISS) -> FAISS:
    """Merge a new FAISS index into an existing one (multi-document support)."""
    existing.merge_from(new_store)
    return existing


def retrieve_chunks(vectorstore: FAISS, query: str, k: int = 5) -> list[Document]:
    """
    Semantic similarity search.
    Returns top-k most relevant chunks for a given query.
    """
    results = vectorstore.similarity_search(query, k=k)
    return results


def format_context(chunks: list[Document]) -> str:
    """Format retrieved chunks into a context string for the LLM."""
    context_parts = []
    for doc in chunks:
        meta = doc.metadata
        context_parts.append(
            f"[Document: {meta['doc_name']} | Page {meta['page']}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(context_parts)
