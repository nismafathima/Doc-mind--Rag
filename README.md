# 📄 DocMind — Document Intelligence RAG System

> Chat with your documents using AI. Upload any PDF or scanned image and ask questions, get summaries, and extract key insights — all running locally for free.

---

## 🏗️ Architecture

```
User uploads PDF/Image
        ↓
  OCR (if scanned)        ← pytesseract / Tesseract
        ↓
  Text Extraction         ← PyMuPDF
        ↓
  Text Chunking           ← LangChain RecursiveTextSplitter
  (chunk_size=500, overlap=50)
        ↓
  Embeddings              ← sentence-transformers/all-MiniLM-L6-v2
        ↓
  Vector Store            ← FAISS (local, no cost)
        ↓
  User asks question
        ↓
  Semantic Search         ← Top-k chunks retrieved
        ↓
  LLM generates answer    ← google/flan-t5-base (HuggingFace)
        ↓
  Answer + Sources shown  ← Streamlit UI
```

---

## 📁 Project Structure

```
doc_rag/
├── app.py                  ← Main Streamlit app (run this)
├── requirements.txt        ← All dependencies
├── utils/
│   ├── __init__.py
│   ├── extractor.py        ← PDF/Image text extraction + OCR
│   ├── rag_pipeline.py     ← Chunking, embedding, FAISS, retrieval
│   └── llm_handler.py      ← LLM for Q&A, summarization, insights
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Install Tesseract OCR (system dependency)
```bash
# Ubuntu/Debian
sudo apt install tesseract-ocr

# Mac
brew install tesseract

# Windows: Download installer from https://github.com/UB-Mannheim/tesseract/wiki
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

App opens at: `http://localhost:8501`

---

## 🚀 Features

| Feature | Description |
|---|---|
| 💬 Chat with documents | Ask any question, get grounded answers |
| 📝 Auto Summary | BART-based abstractive summarization |
| 💡 Key Insights | Extract top 5 insights from any document |
| 📸 OCR Support | Works on scanned PDFs and images |
| 📚 Multi-document | Upload multiple files, search across all |
| 📎 Source highlighting | Shows which page/chunk the answer came from |
| 🔒 100% local | No OpenAI API needed, no cost |

---

## 🧠 Models Used

| Model | Purpose | Source |
|---|---|---|
| `all-MiniLM-L6-v2` | Text embeddings | HuggingFace |
| `google/flan-t5-base` | Q&A generation | HuggingFace |
| `facebook/bart-large-cnn` | Summarization | HuggingFace |
| `Tesseract` | OCR | Open source |
| `FAISS` | Vector similarity search | Meta AI |

---

## 🔧 Upgrade to Better LLM (Optional)

In `utils/llm_handler.py`, change:
```python
QA_MODEL = "google/flan-t5-base"
# Replace with:
QA_MODEL = "mistralai/Mistral-7B-Instruct-v0.1"   # needs GPU
```

---

## 📦 Deploy Free on Streamlit Cloud

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → select `app.py`
4. Done! Live URL in seconds.

---

## 👩‍💻 Built By

**Nisma** — AI/ML Engineer Portfolio Project  
Stack: Python · LangChain · FAISS · HuggingFace · Streamlit
