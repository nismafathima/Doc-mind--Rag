# app.py
# Document Intelligence RAG System — Main Streamlit App
# Run: streamlit run app.py

import streamlit as st
import os
import tempfile
from utils.extractor import extract_text, get_full_text
from utils.rag_pipeline import (
    get_embeddings, chunk_pages, build_vectorstore,
    merge_vectorstores, retrieve_chunks, format_context
)
from utils.llm_handler import (
    load_qa_pipeline, load_summary_pipeline,
    generate_answer, generate_summary, generate_key_insights
)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocMind — Document Intelligence",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
# Design: "Lightbox scanner" — a warm paper-toned canvas with a single inked
# accent, evoking a document scanner passing light over a page. Built for
# Streamlit 1.32.0's actual DOM (testids verified against that version).
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&family=Fira+Code:wght@400;500&display=swap');

    :root {
        --bg: #f9fafc;
        --card: rgba(255, 255, 255, 0.75);
        --border: rgba(200, 200, 200, 0.4);
        --text: #1a1a1a;
        --muted: #6c757d;
        --accent: #4f46e5;   /* Indigo */
        --accent-light: #a5b4fc;
        --gradient: linear-gradient(135deg, #4f46e5, #06b6d4);
    }

    html, body, [data-testid="stAppViewContainer"] {
        background: var(--bg) !important;
        font-family: 'Poppins', sans-serif !important;
        color: var(--text) !important;
    }

    .main .block-container {
        padding: 2rem 2.5rem 4rem !important;
        max-width: 1200px !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: var(--card) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid var(--border) !important;
    }
    [data-testid="stSidebar"] h2 {
        font-size: 1.6rem !important;
        font-weight: 700 !important;
        color: var(--accent) !important;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.9rem !important;
        transition: all 0.25s ease;
    }
    .stButton > button[kind="primary"] {
        background: var(--gradient) !important;
        color: #fff !important;
        padding: 0.6rem 1.3rem !important;
        box-shadow: 0 4px 12px rgba(79,70,229,0.3);
    }
    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(79,70,229,0.4);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        border-bottom: 2px solid var(--border) !important;
        gap: 2rem !important;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600 !important;
        color: var(--muted) !important;
    }
    .stTabs [aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 3px solid var(--accent) !important;
    }

    /* Chat bubbles */
    [data-testid="stChatMessage"] {
        border-radius: 12px !important;
        padding: 1rem 1.2rem !important;
        background: var(--card) !important;
        border: 1px solid var(--border) !important;
        backdrop-filter: blur(10px);
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
        background: var(--accent-light) !important;
        color: #fff !important;
    }

    /* Insight cards */
    .insight-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
    .insight-card b {
        color: var(--accent) !important;
        font-family: 'Fira Code', monospace !important;
        text-transform: uppercase;
        font-size: 0.75rem;
    }

    /* Metric boxes */
    .metric-box {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-box:hover {
        transform: translateY(-4px);
        box-shadow: 0 6px 18px rgba(0,0,0,0.08);
    }
    .metric-box h2 {
        font-size: 2rem !important;
        margin-bottom: 0.5rem !important;
        color: var(--accent);
    }
</style>
""", unsafe_allow_html=True)


# ── Session State Initialization ───────────────────────────────────────────────
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []
if "full_texts" not in st.session_state:
    st.session_state.full_texts = {}
if "embeddings" not in st.session_state:
    st.session_state.embeddings = None
if "qa_pipe" not in st.session_state:
    st.session_state.qa_pipe = None
if "summary_pipe" not in st.session_state:
    st.session_state.summary_pipe = None


# ── Load Models (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading AI models... (first time takes ~1 min)")
def load_models():
    embeddings = get_embeddings()
    qa_pipe = load_qa_pipeline()
    summary_pipe = load_summary_pipeline()
    return embeddings, qa_pipe, summary_pipe


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📄 DocMind")
    st.markdown("*Document Intelligence RAG System*")
    st.divider()

    # File uploader
    st.markdown("### Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF or Image files",
        type=["pdf", "png", "jpg", "jpeg", "tiff"],
        accept_multiple_files=True,
        help="Upload one or more PDFs or scanned images"
    )

    process_btn = st.button("⚡ Process Documents", type="primary", use_container_width=True)

    st.divider()

    # Show uploaded docs
    if st.session_state.uploaded_docs:
        st.markdown("### 📚 Loaded Documents")
        for doc in st.session_state.uploaded_docs:
            st.markdown(f'<span class="doc-badge">📄 {doc}</span>', unsafe_allow_html=True)

    st.divider()

    # Settings
    st.markdown("### ⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (k)", 3, 10, 5,
                      help="More chunks = more context but slower")
    show_sources = st.toggle("Show source chunks", value=True)

    st.divider()

    # Clear button
    if st.button("🗑️ Clear Everything", use_container_width=True):
        st.session_state.vectorstore = None
        st.session_state.chat_history = []
        st.session_state.uploaded_docs = []
        st.session_state.full_texts = {}
        st.rerun()

    st.caption("Built with LangChain · FAISS · HuggingFace · Streamlit")


# ── Process Documents ──────────────────────────────────────────────────────────
if process_btn and uploaded_files:
    embeddings, qa_pipe, summary_pipe = load_models()
    st.session_state.embeddings = embeddings
    st.session_state.qa_pipe = qa_pipe
    st.session_state.summary_pipe = summary_pipe

    progress = st.progress(0, text="Starting...")

    for i, file in enumerate(uploaded_files):
        doc_name = file.name
        if doc_name in st.session_state.uploaded_docs:
            continue  # Skip already processed

        progress.progress((i) / len(uploaded_files), text=f"Processing: {doc_name}")

        # Save to temp file
        # NOTE: use getvalue() instead of read() — UploadedFile is a stream and
        # .read() leaves its cursor at EOF, returning b"" on any later access
        # (e.g. processing again, or Streamlit re-running the script). getvalue()
        # always returns the full buffered bytes regardless of cursor position.
        suffix = "." + doc_name.split(".")[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file.getvalue())
            tmp_path = tmp.name

        file_type = suffix.replace(".", "")

        # Extract text
        with st.spinner(f"Extracting text from {doc_name}..."):
            pages = extract_text(tmp_path, file_type)

        if not pages:
            st.warning(f"No text found in {doc_name}. Skipping.")
            continue

        # Store full text for summarization
        st.session_state.full_texts[doc_name] = get_full_text(pages)

        # Chunk → Embed → Build FAISS index
        with st.spinner(f"Building vector index for {doc_name}..."):
            chunks = chunk_pages(pages, doc_name)
            new_store = build_vectorstore(chunks, embeddings)

            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = new_store
            else:
                st.session_state.vectorstore = merge_vectorstores(
                    st.session_state.vectorstore, new_store
                )

        st.session_state.uploaded_docs.append(doc_name)
        os.unlink(tmp_path)  # Cleanup temp file

        progress.progress((i + 1) / len(uploaded_files), text=f"Done: {doc_name}")

    progress.empty()
    st.success(f"✅ {len(uploaded_files)} document(s) processed and indexed!")
    st.rerun()

elif process_btn and not uploaded_files:
    st.warning("Please upload at least one document first.")


# ── Main Area ──────────────────────────────────────────────────────────────────
st.markdown("# 📄 DocMind — Document Intelligence RAG System")

if not st.session_state.uploaded_docs:
    # Welcome screen
    st.markdown("""
    ### 👋 Welcome! Upload documents in the sidebar to get started.

    **What you can do:**
    - 💬 Chat with your documents — ask any question
    - 📝 Generate automatic summaries
    - 💡 Extract key insights
    - 🔍 Search across multiple documents at once
    - 📸 Works on scanned images too (OCR powered)
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="metric-box">
            <h2>📄</h2>
            <b>PDF Support</b><br/>
            <small>Digital & scanned PDFs</small>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="metric-box">
            <h2>🧠</h2>
            <b>RAG Powered</b><br/>
            <small>FAISS + HuggingFace</small>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="metric-box">
            <h2>🔒</h2>
            <b>100% Local</b><br/>
            <small>No API keys needed</small>
        </div>
        """, unsafe_allow_html=True)

else:
    # ── Tabs ───────────────────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["💬 Chat with Documents", "📝 Summary", "💡 Key Insights"])

    # ── TAB 1: CHAT ────────────────────────────────────────────────────────────
    with tab1:
        st.markdown(f"**{len(st.session_state.uploaded_docs)} document(s) loaded** — Ask anything!")

        # Display chat history
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and show_sources and "sources" in msg:
                    with st.expander("📎 Source Chunks Retrieved"):
                        for src in msg["sources"]:
                            st.markdown(f"""
                            <div class="source-box">
                            📄 <b>{src['doc']}</b> — Page {src['page']}<br/>
                            {src['text'][:300]}...
                            </div>
                            """, unsafe_allow_html=True)

        # Chat input
        if question := st.chat_input("Ask a question about your documents..."):
            # Show user message
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            # Generate answer
            with st.chat_message("assistant"):
                with st.spinner("Searching document and generating answer..."):
                    # Retrieve relevant chunks
                    chunks = retrieve_chunks(
                        st.session_state.vectorstore, question, k=top_k
                    )
                    context = format_context(chunks)

                    # Generate answer
                    answer = generate_answer(
                        st.session_state.qa_pipe, question, context
                    )

                    st.markdown(answer)

                    # Show sources
                    sources = []
                    if show_sources:
                        with st.expander("📎 Source Chunks Retrieved"):
                            for chunk in chunks:
                                src = {
                                    "doc": chunk.metadata["doc_name"],
                                    "page": chunk.metadata["page"],
                                    "text": chunk.page_content
                                }
                                sources.append(src)
                                st.markdown(f"""
                                <div class="source-box">
                                📄 <b>{src['doc']}</b> — Page {src['page']}<br/>
                                {src['text'][:300]}...
                                </div>
                                """, unsafe_allow_html=True)

                    # Save to history
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

    # ── TAB 2: SUMMARY ─────────────────────────────────────────────────────────
    with tab2:
        st.markdown("### 📝 Document Summaries")

        if not st.session_state.full_texts:
            st.info("Process documents first to see summaries.")
        else:
            doc_choice = st.selectbox(
                "Select document to summarize",
                list(st.session_state.full_texts.keys())
            )

            if st.button("Generate Summary", type="primary"):
                with st.spinner("Summarizing document..."):
                    summary = generate_summary(
                        st.session_state.summary_pipe,
                        st.session_state.full_texts[doc_choice]
                    )
                st.markdown(f"""
                <div class="insight-card">
                    <b>📄 {doc_choice}</b><br/><br/>
                    {summary}
                </div>
                """, unsafe_allow_html=True)

    # ── TAB 3: KEY INSIGHTS ────────────────────────────────────────────────────
    with tab3:
        st.markdown("### 💡 Key Insights Extraction")

        if not st.session_state.full_texts:
            st.info("Process documents first to extract insights.")
        else:
            doc_choice_i = st.selectbox(
                "Select document",
                list(st.session_state.full_texts.keys()),
                key="insight_doc"
            )

            if st.button("Extract Key Insights", type="primary"):
                with st.spinner("Extracting insights..."):
                    insights = generate_key_insights(
                        st.session_state.qa_pipe,
                        st.session_state.full_texts[doc_choice_i]
                    )

                st.markdown(f"**Top insights from: {doc_choice_i}**")
                for i, insight in enumerate(insights, 1):
                    st.markdown(f"""
                    <div class="insight-card">
                        <b>💡 Insight {i}</b><br/>
                        {insight}
                    </div>
                    """, unsafe_allow_html=True)
