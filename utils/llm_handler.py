# utils/llm_handler.py
# LLM for answer generation and summarization (HuggingFace, no API cost)

from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch


# ── Model choices (all free on HuggingFace) ────────────────────────────────────
# For Q&A + generation:  "google/flan-t5-base" (fast, lightweight)
# Better quality:        "mistralai/Mistral-7B-Instruct-v0.1" (needs GPU)
# Summarization:         "facebook/bart-large-cnn"

QA_MODEL = "google/flan-t5-base"          # Fast CPU-friendly model
SUMMARY_MODEL = "facebook/bart-large-cnn"  # Great for summarization


def load_qa_pipeline():
    """Load Q&A generation pipeline."""
    pipe = pipeline(
        "text2text-generation",
        model=QA_MODEL,
        max_new_tokens=512,
        device=-1  # CPU; change to 0 for GPU
    )
    return pipe


def load_summary_pipeline():
    """Load summarization pipeline."""
    pipe = pipeline(
        "summarization",
        model=SUMMARY_MODEL,
        max_length=300,
        min_length=80,
        device=-1
    )
    return pipe


def generate_answer(qa_pipe, question: str, context: str) -> str:
    """
    Generate answer from retrieved context using the LLM.
    Prompt engineering: instruct model to answer ONLY from context.
    """
    prompt = f"""Answer the question based only on the context below.
If the answer is not in the context, say 'I could not find this in the document.'

Context:
{context}

Question: {question}

Answer:"""

    result = qa_pipe(prompt, max_new_tokens=300, do_sample=False)
    answer = result[0]["generated_text"].strip()
    return answer


def generate_summary(summary_pipe, text: str) -> str:
    """
    Summarize a document. Handles long texts by chunking if needed.
    BART supports up to ~1024 tokens.
    """
    # Truncate to ~3000 chars for BART's token limit
    truncated = text[:3000]

    result = summary_pipe(truncated, truncation=True)
    summary = result[0]["summary_text"].strip()
    return summary


def generate_key_insights(qa_pipe, text: str) -> list[str]:
    """
    Extract key insights/points from document as a list.
    """
    prompt = f"""Extract 5 key insights or important points from this document.
Format as a numbered list.

Document:
{text[:2000]}

Key Insights:"""

    result = qa_pipe(prompt, max_new_tokens=300, do_sample=False)
    raw = result[0]["generated_text"].strip()

    # Parse into list
    lines = [line.strip() for line in raw.split("\n") if line.strip()]
    insights = [l for l in lines if l and l[0].isdigit() or l.startswith("-")]
    return insights if insights else [raw]
