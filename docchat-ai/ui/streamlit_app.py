"""
streamlit_app.py
-----------------
DocChat AI — main user interface.

Design: white background, blue accents.
Two modes: Document Q&A  |  Toxic Comment Detection

Run:
  uv run streamlit run ui/streamlit_app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import httpx
import time

# -----------------------------------------------------------------------
# Page config — must be first Streamlit call
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="DocChat AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# -----------------------------------------------------------------------
# Custom CSS — white + blue palette
# -----------------------------------------------------------------------
st.markdown("""
<style>
    /* --- Base --- */
    [data-testid="stAppViewContainer"] {
        background-color: #ffffff;
    }
    [data-testid="stSidebar"] {
        background-color: #f0f6ff;
        border-right: 1px solid #dbeafe;
    }
    
    /* --- Typography --- */
    h1, h2, h3 {
        color: #1e3a5f !important;
        font-family: 'Georgia', serif;
    }
    h1 { font-size: 2rem !important; }
    p, label, .stMarkdown {
        color: #374151;
    }

    /* --- Primary button (blue) --- */
    .stButton > button {
        background-color: #2563eb;
        color: #ffffff;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.4rem;
        font-size: 0.95rem;
        font-weight: 600;
        transition: background-color 0.2s ease;
    }
    .stButton > button:hover {
        background-color: #1d4ed8;
        color: #ffffff;
    }
    .stButton > button:active {
        background-color: #1e40af;
    }

    /* --- Text areas and inputs --- */
    .stTextArea textarea, .stTextInput input {
        border: 1.5px solid #93c5fd;
        border-radius: 8px;
        background-color: #f8faff;
        color: #1f2937;
        font-size: 0.9rem;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #2563eb;
        box-shadow: 0 0 0 2px rgba(37,99,235,0.15);
    }

    /* --- Chat bubbles --- */
    .bubble-user {
        background: #dbeafe;
        color: #1e3a5f;
        padding: 0.75rem 1rem;
        border-radius: 14px 14px 4px 14px;
        margin: 6px 0;
        max-width: 90%;
        margin-left: auto;
        font-size: 0.92rem;
    }
    .bubble-ai {
        background: #ffffff;
        color: #111827;
        padding: 0.75rem 1rem;
        border-radius: 14px 14px 14px 4px;
        border: 1.5px solid #bfdbfe;
        margin: 6px 0;
        max-width: 90%;
        font-size: 0.92rem;
    }

    /* --- Toxicity badge colors --- */
    .badge {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .badge-safe     { background: #d1fae5; color: #065f46; }
    .badge-toxic    { background: #fee2e2; color: #991b1b; }
    .badge-insult   { background: #ffedd5; color: #7c2d12; }
    .badge-threat   { background: #fce7f3; color: #831843; }
    .badge-spam     { background: #fef3c7; color: #78350f; }
    .badge-ambiguous{ background: #f3f4f6; color: #374151; }

    /* --- Confidence bar --- */
    .conf-bar-wrap {
        background: #e0e7ff;
        border-radius: 6px;
        height: 8px;
        margin: 4px 0 8px;
        overflow: hidden;
    }
    .conf-bar {
        background: #2563eb;
        height: 8px;
        border-radius: 6px;
        transition: width 0.4s ease;
    }

    /* --- Info card --- */
    .info-card {
        background: #eff6ff;
        border-left: 4px solid #2563eb;
        border-radius: 0 8px 8px 0;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.88rem;
        color: #1e40af;
    }

    /* --- Error card --- */
    .error-card {
        background: #fef2f2;
        border-left: 4px solid #ef4444;
        border-radius: 0 8px 8px 0;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        font-size: 0.88rem;
        color: #991b1b;
    }

    /* Hide streamlit default elements */
    #MainMenu, footer { visibility: hidden; }
    .stDeployButton { display: none; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def call_api(endpoint: str, payload: dict, timeout: int = 30) -> dict | None:
    """Calls the FastAPI backend. Returns None on error."""
    try:
        r = httpx.post(f"{API_BASE}{endpoint}", json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except httpx.ConnectError:
        st.markdown(
            '<div class="error-card">⚠️ Cannot reach the API server. '
            'Make sure it\'s running: <code>uv run uvicorn api.app:app</code></div>',
            unsafe_allow_html=True,
        )
        return None
    except httpx.HTTPStatusError as e:
        st.markdown(
            f'<div class="error-card">⚠️ API error {e.response.status_code}: '
            f'{e.response.text[:200]}</div>',
            unsafe_allow_html=True,
        )
        return None
    except Exception as e:
        st.markdown(
            f'<div class="error-card">⚠️ Unexpected error: {str(e)}</div>',
            unsafe_allow_html=True,
        )
        return None


def badge_html(label: str) -> str:
    cls = f"badge-{label.lower()}" if label.lower() in [
        "safe", "toxic", "insult", "threat", "spam", "ambiguous"
    ] else "badge-ambiguous"
    return f'<span class="badge {cls}">{label}</span>'


def confidence_bar(confidence: int) -> str:
    return (
        f'<div class="conf-bar-wrap">'
        f'<div class="conf-bar" style="width:{confidence}%"></div>'
        f'</div>'
    )


# -----------------------------------------------------------------------
# Session state init
# -----------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "toxic_history" not in st.session_state:
    st.session_state.toxic_history = []


# -----------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 DocChat AI")
    st.markdown("---")

    mode = st.radio(
        "Select Mode",
        ["📄 Document Q&A", "💬 Toxicity Detection"],
        index=0,
    )

    st.markdown("---")
    st.markdown("**About**")
    st.markdown(
        "Fine-tuned TinyLlama model for "
        "document-grounded Q&A and comment moderation. "
        "Runs locally — no data leaves your machine."
    )
    st.markdown("---")

    if mode == "📄 Document Q&A":
        if st.button("🗑️ Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()
    else:
        if st.button("🗑️ Clear History"):
            st.session_state.toxic_history = []
            st.rerun()


# -----------------------------------------------------------------------
# Mode: Document Q&A
# -----------------------------------------------------------------------
if mode == "📄 Document Q&A":
    st.markdown("## 📄 Document Q&A")
    st.markdown("Paste a document below, then ask questions about it.")

    col_doc, col_chat = st.columns([1, 1], gap="large")

    with col_doc:
        st.markdown("**Document**")
        document = st.text_area(
            label="document_input",
            label_visibility="collapsed",
            placeholder="Paste your document text here...",
            height=320,
            key="doc_text",
        )
        char_count = len(document)
        st.caption(f"{char_count:,} characters")

        if char_count > 8000:
            st.markdown(
                '<div class="info-card">ℹ️ Long document — will be truncated to fit context window.</div>',
                unsafe_allow_html=True,
            )

    with col_chat:
        st.markdown("**Chat**")

        # Display history
        chat_container = st.container(height=240)
        with chat_container:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="bubble-user">🧑 {msg["text"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    latency = msg.get("latency_ms", 0)
                    st.markdown(
                        f'<div class="bubble-ai">🤖 {msg["text"]}'
                        f'<br><span style="font-size:0.75rem;color:#9ca3af;">'
                        f'{latency:.0f} ms</span></div>',
                        unsafe_allow_html=True,
                    )

        # Input row
        q_col, btn_col = st.columns([4, 1])
        with q_col:
            question = st.text_input(
                label="question_input",
                label_visibility="collapsed",
                placeholder="Ask a question about the document...",
                key="question",
            )
        with btn_col:
            ask_btn = st.button("Ask", use_container_width=True)

        if ask_btn:
            if not document.strip():
                st.markdown(
                    '<div class="error-card">Please paste a document first.</div>',
                    unsafe_allow_html=True,
                )
            elif not question.strip():
                st.markdown(
                    '<div class="error-card">Please enter a question.</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.session_state.chat_history.append({"role": "user", "text": question})
                with st.spinner("Thinking..."):
                    result = call_api("/ask", {"document": document, "question": question})
                if result:
                    st.session_state.chat_history.append({
                        "role": "ai",
                        "text": result["answer"],
                        "latency_ms": result.get("latency_ms", 0),
                    })
                st.rerun()


# -----------------------------------------------------------------------
# Mode: Toxicity Detection
# -----------------------------------------------------------------------
else:
    st.markdown("## 💬 Toxicity Detection")
    st.markdown("Analyze comments for harmful content.")

    input_col, result_col = st.columns([1, 1], gap="large")

    with input_col:
        st.markdown("**Enter a comment**")
        comment_text = st.text_area(
            label="comment_input",
            label_visibility="collapsed",
            placeholder="Type or paste a comment here...",
            height=120,
            key="comment",
        )

        btn_row = st.columns([1, 1])
        with btn_row[0]:
            analyze_btn = st.button("Analyze", use_container_width=True)
        with btn_row[1]:
            batch_mode = st.checkbox("Batch mode", value=False)

        # Batch input
        if batch_mode:
            batch_input = st.text_area(
                "One comment per line:",
                height=120,
                placeholder="Comment 1\nComment 2\nComment 3",
                key="batch_input",
            )
            batch_btn = st.button("Analyze All", use_container_width=True)
        else:
            batch_btn = False

    with result_col:
        st.markdown("**Results**")

        if analyze_btn and not batch_mode:
            if not comment_text.strip():
                st.markdown(
                    '<div class="error-card">Please enter a comment to analyze.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.spinner("Analyzing..."):
                    result = call_api("/predict", {"comment": comment_text})
                if result:
                    st.session_state.toxic_history.insert(0, {
                        "comment": comment_text,
                        "result": result,
                    })
                    # Show latest result prominently
                    label = result["label"]
                    conf = result["confidence"]
                    reason = result["reason"]

                    st.markdown(f"**Label:** {badge_html(label)}", unsafe_allow_html=True)
                    st.markdown(
                        f"**Confidence:** {conf}%"
                        + confidence_bar(conf),
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"**Reason:** {reason}")
                    st.caption(f"Latency: {result.get('latency_ms', 0):.0f} ms")

        if batch_btn and batch_mode:
            lines = [l.strip() for l in batch_input.strip().split("\n") if l.strip()]
            if not lines:
                st.markdown(
                    '<div class="error-card">Please enter at least one comment.</div>',
                    unsafe_allow_html=True,
                )
            elif len(lines) > 50:
                st.markdown(
                    '<div class="error-card">Max 50 comments per batch.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.spinner(f"Analyzing {len(lines)} comments..."):
                    result = call_api("/batch_predict", {"comments": lines})
                if result:
                    for comment, r in zip(lines, result["results"]):
                        with st.expander(f"{badge_html(r['label'])} — {comment[:50]}...", expanded=False):
                            st.markdown(
                                f"**Confidence:** {r['confidence']}%"
                                + confidence_bar(r['confidence']),
                                unsafe_allow_html=True,
                            )
                            st.markdown(f"**Reason:** {r['reason']}")
                    st.caption(f"Total latency: {result.get('total_latency_ms', 0):.0f} ms")

    # Recent history
    if st.session_state.toxic_history:
        st.markdown("---")
        st.markdown("**Recent analyses**")
        for item in st.session_state.toxic_history[:5]:
            r = item["result"]
            st.markdown(
                f"{badge_html(r['label'])} &nbsp; "
                f"<span style='color:#6b7280;font-size:0.85rem;'>"
                f"{item['comment'][:70]}...</span>",
                unsafe_allow_html=True,
            )
