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

# ── Custom CSS ──────────────────────────
st.markdown("""
<style>
    /* ═══════════════════════════════════════════════════════════════
       DocMind — Premium AI SaaS UI
       Design: Deep space dark + indigo-violet gradient system
       Typography: Inter (system) for UI, monospace for code
    ═══════════════════════════════════════════════════════════════ */

    /* ── Google Fonts ─────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ── CSS Variables ────────────────────────────────────────────── */
    :root {
        --bg-base:        #070b14;
        --bg-surface:     #0d1220;
        --bg-card:        rgba(255, 255, 255, 0.04);
        --bg-card-hover:  rgba(255, 255, 255, 0.07);
        --glass-border:   rgba(255, 255, 255, 0.08);
        --glass-border-h: rgba(139, 92, 246, 0.45);

        --accent-violet:  #8b5cf6;
        --accent-indigo:  #6366f1;
        --accent-blue:    #3b82f6;
        --accent-cyan:    #22d3ee;
        --accent-glow:    rgba(139, 92, 246, 0.3);

        --grad-primary:   linear-gradient(135deg, #8b5cf6 0%, #6366f1 50%, #3b82f6 100%);
        --grad-surface:   linear-gradient(160deg, rgba(139,92,246,0.08) 0%, rgba(59,130,246,0.04) 100%);
        --grad-card:      linear-gradient(145deg, rgba(255,255,255,0.06) 0%, rgba(255,255,255,0.02) 100%);

        --text-primary:   #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted:     #475569;

        --radius-sm:  8px;
        --radius-md:  14px;
        --radius-lg:  20px;
        --radius-xl:  28px;

        --shadow-glow:   0 0 40px rgba(139, 92, 246, 0.15);
        --shadow-card:   0 8px 32px rgba(0, 0, 0, 0.4), 0 1px 0 rgba(255,255,255,0.06) inset;
        --shadow-hover:  0 16px 48px rgba(0, 0, 0, 0.5), 0 0 20px rgba(139, 92, 246, 0.2);

        --transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1);
    }

    /* ── Base & Reset ─────────────────────────────────────────────── */
    html, body, [data-testid="stAppViewContainer"] {
        background-color: var(--bg-base) !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color: var(--text-primary) !important;
    }

    /* Animated mesh background */
    [data-testid="stAppViewContainer"]::before {
        content: '';
        position: fixed;
        top: 0; left: 0; right: 0; bottom: 0;
        background:
            radial-gradient(ellipse 80% 60% at 10% 0%, rgba(99,102,241,0.12) 0%, transparent 60%),
            radial-gradient(ellipse 60% 50% at 90% 10%, rgba(139,92,246,0.10) 0%, transparent 55%),
            radial-gradient(ellipse 50% 40% at 50% 100%, rgba(59,130,246,0.08) 0%, transparent 60%);
        pointer-events: none;
        z-index: 0;
    }

    .main .block-container {
        padding: 2rem 2.5rem 4rem !important;
        max-width: 1200px !important;
        position: relative;
        z-index: 1;
    }

    /* ── Hide Streamlit chrome ────────────────────────────────────── */
    #MainMenu, footer, header { visibility: hidden !important; }
    [data-testid="stDecoration"] { display: none !important; }

    /* ── Sidebar ──────────────────────────────────────────────────── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0c1022 0%, #0a0e1a 100%) !important;
        border-right: 1px solid var(--glass-border) !important;
        box-shadow: 4px 0 30px rgba(0,0,0,0.5) !important;
    }

    [data-testid="stSidebar"]::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 200px;
        background: linear-gradient(180deg, rgba(139,92,246,0.08) 0%, transparent 100%);
        pointer-events: none;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding: 1.5rem 1.25rem !important;
    }

    /* Sidebar heading (DocMind brand) */
    [data-testid="stSidebar"] h2 {
        font-size: 1.4rem !important;
        font-weight: 700 !important;
        background: var(--grad-primary);
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        letter-spacing: -0.02em !important;
        margin-bottom: 0.1rem !important;
    }

    [data-testid="stSidebar"] em {
        color: var(--text-muted) !important;
        font-size: 0.75rem !important;
        font-style: normal !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
    }

    /* Sidebar section labels */
    [data-testid="stSidebar"] h3 {
        font-size: 0.7rem !important;
        font-weight: 600 !important;
        color: var(--text-muted) !important;
        text-transform: uppercase !important;
        letter-spacing: 0.1em !important;
        margin: 1.25rem 0 0.6rem !important;
    }

    /* Sidebar divider */
    [data-testid="stSidebar"] hr {
        border-color: var(--glass-border) !important;
        margin: 1rem 0 !important;
    }

    /* Sidebar caption */
    [data-testid="stSidebar"] .stCaption, 
    [data-testid="stSidebar"] small {
        color: var(--text-muted) !important;
        font-size: 0.7rem !important;
    }

    /* ── File Uploader ────────────────────────────────────────────── */
    [data-testid="stFileUploader"] {
        background: var(--bg-card) !important;
        border: 2px dashed rgba(99,102,241,0.35) !important;
        border-radius: var(--radius-lg) !important;
        padding: 1rem !important;
        transition: var(--transition) !important;
        backdrop-filter: blur(12px) !important;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: var(--accent-violet) !important;
        background: rgba(139,92,246,0.06) !important;
        box-shadow: 0 0 24px rgba(139,92,246,0.15) !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        background: transparent !important;
        border: none !important;
    }

    [data-testid="stFileUploader"] label {
        color: var(--text-secondary) !important;
        font-size: 0.8rem !important;
    }

    /* ── Buttons ──────────────────────────────────────────────────── */
    .stButton > button {
        border-radius: var(--radius-md) !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
        font-size: 0.82rem !important;
        letter-spacing: 0.01em !important;
        transition: var(--transition) !important;
        border: none !important;
        cursor: pointer !important;
    }

    /* Primary button */
    .stButton > button[kind="primary"],
    .stButton > button[data-testid*="primary"] {
        background: var(--grad-primary) !important;
        color: #ffffff !important;
        box-shadow: 0 4px 20px rgba(139,92,246,0.35) !important;
        padding: 0.6rem 1.25rem !important;
    }

    .stButton > button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 28px rgba(139,92,246,0.5) !important;
        filter: brightness(1.08) !important;
    }

    .stButton > button[kind="primary"]:active {
        transform: translateY(0px) !important;
    }

    /* Secondary / default button */
    .stButton > button:not([kind="primary"]) {
        background: var(--bg-card) !important;
        color: var(--text-secondary) !important;
        border: 1px solid var(--glass-border) !important;
        backdrop-filter: blur(8px) !important;
    }

    .stButton > button:not([kind="primary"]):hover {
        background: var(--bg-card-hover) !important;
        border-color: var(--glass-border-h) !important;
        color: var(--text-primary) !important;
        transform: translateY(-1px) !important;
    }

    /* ── Tabs ─────────────────────────────────────────────────────── */
    [data-testid="stTabs"] {
        gap: 0 !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        background: var(--bg-card) !important;
        border-radius: var(--radius-md) !important;
        padding: 4px !important;
        border: 1px solid var(--glass-border) !important;
        backdrop-filter: blur(12px) !important;
        gap: 2px !important;
    }

    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        color: var(--text-muted) !important;
        border-radius: 10px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.45rem 1rem !important;
        border: none !important;
        transition: var(--transition) !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-secondary) !important;
        background: rgba(255,255,255,0.04) !important;
    }

    .stTabs [aria-selected="true"] {
        background: var(--grad-primary) !important;
        color: #ffffff !important;
        box-shadow: 0 2px 12px rgba(139,92,246,0.35) !important;
    }

    .stTabs [data-baseweb="tab-panel"] {
        padding-top: 1.5rem !important;
    }

    /* ── Slider ───────────────────────────────────────────────────── */
    [data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
        background: var(--grad-primary) !important;
        border: 2px solid rgba(255,255,255,0.2) !important;
        box-shadow: 0 0 12px rgba(139,92,246,0.5) !important;
    }

    [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stSliderTrack"] {
        background: var(--bg-card) !important;
        border-radius: 999px !important;
    }

    /* ── Toggle ───────────────────────────────────────────────────── */
    [data-testid="stToggle"] label {
        color: var(--text-secondary) !important;
        font-size: 0.82rem !important;
    }

    /* ── Select box ───────────────────────────────────────────────── */
    [data-testid="stSelectbox"] > div > div {
        background: var(--bg-card) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        backdrop-filter: blur(8px) !important;
        transition: var(--transition) !important;
    }

    [data-testid="stSelectbox"] > div > div:hover {
        border-color: var(--glass-border-h) !important;
        box-shadow: 0 0 0 3px rgba(139,92,246,0.1) !important;
    }

    /* ── Chat Interface ───────────────────────────────────────────── */
    [data-testid="stChatMessage"] {
        border-radius: var(--radius-lg) !important;
        margin-bottom: 1rem !important;
        padding: 1rem 1.25rem !important;
        backdrop-filter: blur(16px) !important;
        border: 1px solid var(--glass-border) !important;
        transition: var(--transition) !important;
        animation: fadeSlideIn 0.3s ease both !important;
    }

    [data-testid="stChatMessage"]:hover {
        border-color: var(--glass-border-h) !important;
        box-shadow: var(--shadow-hover) !important;
    }

    /* User message */
    [data-testid="stChatMessage"][data-testid*="user"],
    .stChatMessage:has([data-testid="chatAvatarIcon-user"]) {
        background: linear-gradient(135deg, rgba(139,92,246,0.12) 0%, rgba(99,102,241,0.08) 100%) !important;
        border-color: rgba(139,92,246,0.2) !important;
    }

    /* Assistant message */
    [data-testid="stChatMessage"][data-testid*="assistant"],
    .stChatMessage:has([data-testid="chatAvatarIcon-assistant"]) {
        background: var(--grad-card) !important;
    }

    /* Chat avatar */
    [data-testid="chatAvatarIcon-user"],
    [data-testid="chatAvatarIcon-assistant"] {
        background: var(--grad-primary) !important;
        border-radius: 50% !important;
        box-shadow: 0 0 12px rgba(139,92,246,0.4) !important;
    }

    /* Chat input */
    [data-testid="stChatInputContainer"] {
        background: rgba(13,18,32,0.9) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-xl) !important;
        backdrop-filter: blur(20px) !important;
        padding: 0.25rem 0.5rem !important;
        box-shadow: 0 -4px 30px rgba(0,0,0,0.3), var(--shadow-glow) !important;
        transition: var(--transition) !important;
    }

    [data-testid="stChatInputContainer"]:focus-within {
        border-color: var(--accent-violet) !important;
        box-shadow: 0 -4px 30px rgba(0,0,0,0.3), 0 0 0 3px rgba(139,92,246,0.15) !important;
    }

    [data-testid="stChatInput"] textarea {
        background: transparent !important;
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.9rem !important;
        caret-color: var(--accent-violet) !important;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-muted) !important;
    }

    /* ── Expander (Source Chunks) ─────────────────────────────────── */
    [data-testid="stExpander"] {
        background: rgba(255,255,255,0.02) !important;
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-md) !important;
        backdrop-filter: blur(8px) !important;
        overflow: hidden !important;
        transition: var(--transition) !important;
    }

    [data-testid="stExpander"]:hover {
        border-color: rgba(99,102,241,0.25) !important;
    }

    [data-testid="stExpander"] summary {
        color: var(--text-secondary) !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding: 0.65rem 1rem !important;
    }

    /* ── Progress Bar ─────────────────────────────────────────────── */
    .stProgress > div > div > div {
        background: var(--grad-primary) !important;
        border-radius: 999px !important;
        box-shadow: 0 0 12px rgba(139,92,246,0.5) !important;
    }

    .stProgress > div > div {
        background: rgba(255,255,255,0.05) !important;
        border-radius: 999px !important;
    }

    /* ── Alerts & Info ────────────────────────────────────────────── */
    [data-testid="stAlert"],
    .stSuccess, .stWarning, .stInfo {
        border-radius: var(--radius-md) !important;
        backdrop-filter: blur(8px) !important;
        border-left-width: 3px !important;
        font-size: 0.85rem !important;
    }

    [data-testid="stAlert"][data-baseweb="notification"] {
        background: rgba(139,92,246,0.08) !important;
        border-color: var(--accent-violet) !important;
    }

    /* ── Spinner ──────────────────────────────────────────────────── */
    [data-testid="stSpinner"] {
        color: var(--accent-violet) !important;
    }

    /* ── Markdown typography ──────────────────────────────────────── */
    .stMarkdown h1 {
        font-size: 2rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.03em !important;
        background: var(--grad-primary);
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        line-height: 1.2 !important;
        margin-bottom: 0.25rem !important;
    }

    .stMarkdown h2, .stMarkdown h3 {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em !important;
    }

    .stMarkdown h3 {
        font-size: 1.1rem !important;
        color: var(--text-secondary) !important;
    }

    .stMarkdown p, .stMarkdown li {
        color: var(--text-secondary) !important;
        line-height: 1.7 !important;
        font-size: 0.9rem !important;
    }

    .stMarkdown strong {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }

    .stMarkdown code {
        background: rgba(139,92,246,0.12) !important;
        color: var(--accent-cyan) !important;
        border-radius: 4px !important;
        padding: 0.1em 0.4em !important;
        font-size: 0.82em !important;
        border: 1px solid rgba(139,92,246,0.2) !important;
    }

    /* ── Custom component classes ─────────────────────────────────── */

    /* Document badge */
    .doc-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: linear-gradient(135deg, rgba(139,92,246,0.15), rgba(99,102,241,0.1));
        color: #a78bfa;
        border: 1px solid rgba(139,92,246,0.3);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.72rem;
        font-weight: 500;
        margin: 3px 2px;
        letter-spacing: 0.01em;
        backdrop-filter: blur(8px);
        transition: var(--transition);
    }

    .doc-badge:hover {
        background: linear-gradient(135deg, rgba(139,92,246,0.25), rgba(99,102,241,0.18));
        border-color: rgba(139,92,246,0.5);
        transform: translateY(-1px);
    }

    /* Source chunk box */
    .source-box {
        background: linear-gradient(135deg, rgba(13,18,32,0.9), rgba(15,20,36,0.8));
        border: 1px solid var(--glass-border);
        border-left: 3px solid var(--accent-indigo);
        padding: 12px 16px;
        border-radius: var(--radius-sm);
        font-size: 0.78rem;
        color: var(--text-muted);
        margin-top: 8px;
        backdrop-filter: blur(12px);
        line-height: 1.6;
        transition: var(--transition);
    }

    .source-box:hover {
        border-left-color: var(--accent-violet);
        color: var(--text-secondary);
        background: rgba(255,255,255,0.03);
    }

    .source-box b {
        color: var(--text-secondary) !important;
        font-weight: 600;
    }

    /* Insight card */
    .insight-card {
        background: var(--grad-card);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius-md);
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.75rem;
        backdrop-filter: blur(16px);
        transition: var(--transition);
        position: relative;
        overflow: hidden;
    }

    .insight-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px; height: 100%;
        background: var(--grad-primary);
        border-radius: 3px 0 0 3px;
    }

    .insight-card:hover {
        border-color: var(--glass-border-h);
        transform: translateX(3px);
        box-shadow: var(--shadow-card);
    }

    .insight-card b {
        color: var(--accent-violet) !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
        letter-spacing: 0.08em !important;
        display: block;
        margin-bottom: 6px;
    }

    /* Metric / feature card */
    .metric-box {
        background: var(--grad-card);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius-lg);
        padding: 1.75rem 1.25rem;
        text-align: center;
        backdrop-filter: blur(20px);
        box-shadow: var(--shadow-card);
        transition: var(--transition);
        position: relative;
        overflow: hidden;
    }

    .metric-box::after {
        content: '';
        position: absolute;
        bottom: 0; left: 10%; right: 10%;
        height: 1px;
        background: var(--grad-primary);
        opacity: 0;
        transition: var(--transition);
    }

    .metric-box:hover {
        border-color: var(--glass-border-h);
        transform: translateY(-4px);
        box-shadow: var(--shadow-hover);
    }

    .metric-box:hover::after {
        opacity: 1;
    }

    .metric-box h2 {
        font-size: 2rem !important;
        margin-bottom: 0.4rem !important;
        filter: drop-shadow(0 0 8px rgba(139,92,246,0.4));
    }

    .metric-box b {
        color: var(--text-primary) !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        display: block;
        margin-bottom: 4px;
    }

    .metric-box small {
        color: var(--text-muted) !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.03em;
    }

    /* ── Welcome screen title area ────────────────────────────────── */
    .welcome-headline {
        font-size: 2.4rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        background: var(--grad-primary);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        line-height: 1.15;
        margin-bottom: 0.5rem;
    }

    /* ── Animations ───────────────────────────────────────────────── */
    @keyframes fadeSlideIn {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulseGlow {
        0%, 100% { box-shadow: 0 0 20px rgba(139,92,246,0.2); }
        50%       { box-shadow: 0 0 40px rgba(139,92,246,0.4); }
    }

    /* Reduced-motion respect */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }

    /* ── Mobile responsive ────────────────────────────────────────── */
    @media (max-width: 768px) {
        .main .block-container {
            padding: 1rem 1rem 3rem !important;
        }

        .stMarkdown h1 {
            font-size: 1.5rem !important;
        }

        .metric-box {
            padding: 1.25rem 0.9rem !important;
        }

        .metric-box h2 {
            font-size: 1.5rem !important;
        }

        [data-testid="stChatMessage"] {
            padding: 0.75rem 0.9rem !important;
        }

        .stTabs [data-baseweb="tab"] {
            padding: 0.4rem 0.65rem !important;
            font-size: 0.75rem !important;
        }
    }

    /* ── Scrollbar styling ────────────────────────────────────────── */
    ::-webkit-scrollbar {
        width: 5px;
        height: 5px;
    }

    ::-webkit-scrollbar-track {
        background: var(--bg-surface);
    }

    ::-webkit-scrollbar-thumb {
        background: rgba(139,92,246,0.3);
        border-radius: 999px;
    }

    ::-webkit-scrollbar-thumb:hover {
        background: rgba(139,92,246,0.55);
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
