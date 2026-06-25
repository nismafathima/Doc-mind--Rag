# utils/extractor.py
# Handles text extraction from PDF, scanned PDF, and images

import fitz  # PyMuPDF
import pdfplumber
import pytesseract
from PIL import Image
import io
import os


def extract_text_from_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF file page by page.
    Falls back to OCR if a page has no selectable text (scanned).
    Returns: list of dicts → [{"page": 1, "text": "..."}, ...]
    """
    pages = []

    # First try PyMuPDF for fast text extraction
    doc = fitz.open(file_path)
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text().strip()

        # If no text found → page is scanned → use OCR
        if not text:
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_bytes))
            text = pytesseract.image_to_string(img).strip()
            source = "ocr"
        else:
            source = "digital"

        if text:
            pages.append({
                "page": page_num + 1,
                "text": text,
                "source": source
            })

    doc.close()
    return pages


def extract_text_from_image(file_path: str) -> list[dict]:
    """
    Extract text from an image file using OCR (Tesseract).
    Returns: list with single dict for consistency.
    """
    img = Image.open(file_path)
    text = pytesseract.image_to_string(img).strip()
    return [{"page": 1, "text": text, "source": "ocr"}]


def extract_text(file_path: str, file_type: str) -> list[dict]:
    """
    Main entry point. Routes to correct extractor based on file type.
    """
    if file_type == "pdf":
        return extract_text_from_pdf(file_path)
    elif file_type in ["png", "jpg", "jpeg", "tiff", "bmp"]:
        return extract_text_from_image(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")


def get_full_text(pages: list[dict]) -> str:
    """Merge all pages into one string for summarization."""
    return "\n\n".join([f"[Page {p['page']}]\n{p['text']}" for p in pages])
