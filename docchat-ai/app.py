"""
app.py
------
Streamlit frontend for DocChat AI.
White and blue UI theme. Talks to the FastAPI backend.

Usage:
    uv run streamlit run app.py
"""

import time
from typing import Optional

import httpx
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="DocChat AI",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — white and blue theme, dark titles
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&family=Syne:wght@700&display=swap');

    /* Base */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
        background-color: #ffffff;
        color: #1e293b;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #f8fafc;
        border-right: 1.5px solid #e2e8f0;
    }

    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Main area */
    .main .block-container {
        padding-top: 2rem;
        max-width: 900px;
    }

    /* Title */
    h1 { font-family: 'Syne', sans-serif !important; color: #0f172a !important; }
    h2, h3 { color: #1e293b !important; }

    /* Cards */
    .stCard {
        border: 1.5px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem;
        background: #ffffff;
        margin-bottom: 1rem;
    }

    /* Buttons */
    .stButton > button {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 500 !important;
        padding: 0.5rem 1.2rem !important;
        transition: background 0.15s !important;
    }

    .stButton > button:hover {
        background-color: #1d4ed8 !important;
    }

    /* Text inputs / textareas */
    .stTextArea textarea, .stTextInput input {
        border: 1.5px solid #e2e8f0 !important;
        border-radius: 10px !important;
        font-family: 'DM Sans', sans-serif !important;
        font-size: 14px !important;
    }

    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.1) !important;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Sans', sans-serif !important;
        font-weight: 500 !important;
        color: #64748b !important;
    }

    .stTabs [aria-selected="true"] {
        color: #2563eb !important;
        border-bottom-color: #2563eb !important;
    }

    /* Chat messages */
    .chat-user {
        background: #2563eb;
        color: #fff;
        padding: 10px 14px;
        border-radius: 14px 14px 4px 14px;
        margin: 6px 0;
        font-size: 14px;
        max-width: 75%;
        margin-left: auto;
        line-height: 1.6;
    }

    .chat-ai {
        background: #f8fafc;
        color: #1e293b;
        padding: 10px 14px;
        border-radius: 14px 14px 14px 4px;
        margin: 6px 0;
        font-size: 14px;
        border: 1.5px solid #e2e8f0;
        max-width: 75%;
        line-height: 1.6;
    }

    .chat-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 3px;
    }

    /* Result badges */
    .badge-toxic {
        background: #fef2f2; color: #b91c1c;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 600;
        display: inline-block;
    }
    .badge-borderline {
        background: #fffbeb; color: #d97706;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 600;
        display: inline-block;
    }
    .badge-safe {
        background: #f0fdf4; color: #16a34a;
        padding: 4px 12px; border-radius: 20px;
        font-size: 13px; font-weight: 600;
        display: inline-block;
    }

    /* Divider */
    hr { border-top: 1px solid #e2e8f0; margin: 1rem 0; }

    /* Metric */
    [data-testid="stMetricValue"] {
        color: #2563eb !important;
        font-family: 'Syne', sans-serif !important;
    }

    /* Info / warning / success boxes */
    .stAlert { border-radius: 10px !important; }

    /* Sidebar label */
    .sidebar-label {
        font-size: 11px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "api_url" not in st.session_state:
    st.session_state.api_url = "http://localhost:8000"


# ---------------------------------------------------------------------------
# API helpers
# ---------------------------------------------------------------------------
def call_api(endpoint: str, payload: dict) -> Optional[dict]:
    try:
        resp = httpx.post(
            f"{st.session_state.api_url}{endpoint}",
            json=payload,
            timeout=60.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to the backend. Make sure: `uv run uvicorn api:app --reload`")
        return None
    except httpx.HTTPStatusError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def check_api_health() -> bool:
    try:
        resp = httpx.get(f"{st.session_state.api_url}/", timeout=3.0)
        return resp.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 💬 DocChat AI")
    st.markdown("---")

    st.markdown('<p class="sidebar-label">API Backend</p>', unsafe_allow_html=True)
    api_url = st.text_input("URL", value=st.session_state.api_url, label_visibility="collapsed")
    st.session_state.api_url = api_url

    if st.button("Check Connection", use_container_width=True):
        if check_api_health():
            st.success("Backend is running")
        else:
            st.warning("Backend not reachable")

    st.markdown("---")
    st.markdown('<p class="sidebar-label">Sample Documents</p>', unsafe_allow_html=True)

    SAMPLE_DOCS = {
        "Leave Policy": (
            "Company Leave Policy — Effective January 2024. "
            "All full-time employees are entitled to 18 days of paid annual leave per year. "
            "Maternity leave: 26 weeks (12 weeks fully paid). "
            "Paternity leave: 2 weeks fully paid. "
            "Leave carry-forward: capped at 5 days. "
            "Sick leave beyond 3 consecutive days requires a medical certificate."
        ),
        "Climate Report": (
            "Climate Research Summary 2010–2023. "
            "Global surface warming trend: 0.18°C per decade. "
            "Arctic anomalies: 3.1x the global average. "
            "Sea level rise: 3.7mm/year. "
            "CO2 crossed 420 ppm in May 2023, the highest in 800,000 years."
        ),
        "Product Spec": (
            "NovaScan X3 Portable Scanner. "
            "Resolution: 600 DPI. Speed: 8 pages/minute. "
            "Battery: 3200 mAh (~150 scans/charge). Weight: 380g. "
            "Formats: PDF, JPEG, PNG, searchable PDF. OCR: 32 languages. "
            "Warranty: 2 years hardware."
        ),
    }

    for name, doc in SAMPLE_DOCS.items():
        if st.button(f"📄 {name}", use_container_width=True):
            st.session_state["loaded_doc"] = doc
            st.session_state.chat_history = []
            st.rerun()

    st.markdown("---")
    st.markdown('<p class="sidebar-label">About</p>', unsafe_allow_html=True)
    st.caption(
        "Fine-tuned TinyLlama-1.1B via LoRA. "
        "Answers grounded strictly in the provided document. "
        "No RAG, no vector DB — model trained end-to-end."
    )


# ---------------------------------------------------------------------------
# Main content — two tabs
# ---------------------------------------------------------------------------
st.markdown("# DocChat AI")
st.markdown("*Document Q&A · Toxicity Detection · Locally fine-tuned LLM*")
st.markdown("---")

tab_qa, tab_tox = st.tabs(["📄 Document Q&A", "⚠️ Toxicity Detection"])


# ============================================================
# TAB 1 — Document Q&A
# ============================================================
with tab_qa:
    col_doc, col_chat = st.columns([1, 1.1], gap="large")

    with col_doc:
        st.markdown("**Source Document**")
        default_doc = st.session_state.get("loaded_doc", "")
        doc_text = st.text_area(
            "Paste your document here",
            value=default_doc,
            height=280,
            placeholder="Paste any document — reports, policies, specs, research summaries...",
            label_visibility="collapsed",
        )
        st.session_state["loaded_doc"] = doc_text

        if doc_text.strip():
            word_count = len(doc_text.split())
            st.success(f"Document loaded — {word_count} words")
        else:
            st.info("No document loaded. Paste text or pick a sample from the sidebar.")

    with col_chat:
        st.markdown("**Chat**")

        # Chat history display
        chat_container = st.container()
        with chat_container:
            if not st.session_state.chat_history:
                st.caption("Ask a question about your document to get started.")
            else:
                for msg in st.session_state.chat_history:
                    if msg["role"] == "user":
                        st.markdown(
                            f'<p class="chat-label">You</p>'
                            f'<div class="chat-user">{msg["content"]}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        grounded_tag = "" if msg.get("grounded", True) else " *(not found in doc)*"
                        st.markdown(
                            f'<p class="chat-label">DocChat AI</p>'
                            f'<div class="chat-ai">{msg["content"]}{grounded_tag}</div>',
                            unsafe_allow_html=True,
                        )

        st.markdown("")
        q_col, btn_col = st.columns([5, 1])
        with q_col:
            question = st.text_input(
                "Ask a question",
                placeholder="Ask anything about the document...",
                label_visibility="collapsed",
                key="qa_input",
            )
        with btn_col:
            ask_clicked = st.button("Ask", use_container_width=True)

        if (ask_clicked or question) and question:
            if not doc_text.strip() or len(doc_text.strip()) < 20:
                st.warning("Please load a document first.")
            else:
                st.session_state.chat_history.append({"role": "user", "content": question})

                with st.spinner("Thinking..."):
                    result = call_api("/ask", {
                        "document": doc_text,
                        "question": question,
                    })

                if result:
                    st.session_state.chat_history.append({
                        "role": "ai",
                        "content": result["answer"],
                        "grounded": result["grounded"],
                    })
                    st.rerun()

        if st.button("Clear chat", key="clear_chat"):
            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# TAB 2 — Toxicity Detection
# ============================================================
with tab_tox:
    st.markdown("**Analyze a comment for toxicity**")
    st.caption("The model classifies comments as toxic, borderline, or safe — with explanation and confidence.")

    comment_input = st.text_area(
        "Comment",
        height=100,
        placeholder="Paste a comment, review, or user-generated text...",
        label_visibility="collapsed",
    )

    col_analyze, col_batch = st.columns([1, 1])

    with col_analyze:
        analyze_clicked = st.button("Analyze Comment", use_container_width=True)

    with col_batch:
        batch_clicked = st.button("Run Batch Examples", use_container_width=True)

    # --- Single analysis ---
    if analyze_clicked:
        if not comment_input.strip():
            st.warning("Please enter a comment to analyze.")
        else:
            with st.spinner("Analyzing..."):
                result = call_api("/predict", {"comment": comment_input})

            if result:
                st.markdown("---")
                label = result["label"]
                badge_class = f"badge-{label}"

                c1, c2 = st.columns([1, 2])
                with c1:
                    st.markdown(
                        f'<span class="{badge_class}">{label.capitalize()}</span>',
                        unsafe_allow_html=True,
                    )
                    st.metric("Confidence", f"{int(result['confidence'] * 100)}%")
                with c2:
                    st.markdown(f"**Category:** {result['category']}")
                    st.markdown(f"**Explanation:** {result['explanation']}")
                    st.caption(f"Latency: {result['latency_ms']} ms")

    # --- Batch examples ---
    if batch_clicked:
        sample_comments = [
            "You are absolutely worthless and should just disappear.",
            "I really appreciate how detailed this explanation is!",
            "This product is terrible and the seller is a complete scammer.",
            "I disagree with your approach, but I see where you're coming from.",
            "Go back to where you came from, nobody wants you here.",
        ]

        st.markdown("---")
        st.markdown("**Batch results**")

        with st.spinner("Processing batch..."):
            result = call_api("/batch_predict", {"comments": sample_comments})

        if result:
            st.caption(f"Total latency: {result['total_latency_ms']} ms · {result['count']} comments")
            for item in result["results"]:
                label = item["label"]
                badge_class = f"badge-{label}"
                with st.expander(f"{item['comment'][:70]}..."):
                    st.markdown(
                        f'<span class="{badge_class}">{label.capitalize()}</span> &nbsp; '
                        f'<small>Confidence: {int(item["confidence"] * 100)}% · {item["category"]}</small>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"*{item['explanation']}*")
