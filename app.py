"""
app.py  —  AetherMind RAG  |  Aurora Glass Document Intelligence Studio
Handles PDF / TXT / Image OCR, fast chunking, clean reset on new file upload,
grounded Gemini Q&A with live source inspection, and Read-Aloud voice synthesis.
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
import streamlit.components.v1 as components
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

st.set_page_config(
    page_title="AetherMind RAG • Document Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Aurora Indigo & Cyan Glassmorphism Styles + Readability Fix ───────────────
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }

        h1, h2, h3, h4 {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            letter-spacing: -0.02em;
        }

        .stApp {
            background-color: #060913;
            background-image:
                radial-gradient(at 10% 8%, rgba(99, 102, 241, 0.18) 0px, transparent 42%),
                radial-gradient(at 90% 10%, rgba(6, 182, 212, 0.15) 0px, transparent 45%),
                radial-gradient(at 50% 100%, rgba(139, 92, 246, 0.10) 0px, transparent 55%);
            color: #F8FAFC;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(11, 16, 30, 0.96) 0%, rgba(6, 9, 19, 0.98) 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }

        .aurora-header {
            background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(10, 15, 29, 0.94) 100%);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(99, 102, 241, 0.30);
            border-radius: 22px;
            padding: 22px 28px;
            margin-bottom: 20px;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }

        .aurora-title {
            background: linear-gradient(90deg, #FFFFFF 0%, #A5B4FC 50%, #67E8F9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 1.85rem;
            font-weight: 800;
            margin: 6px 0 4px 0;
            line-height: 1.15;
        }

        .aurora-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: #A5B4FC !important;
            background: rgba(99, 102, 241, 0.14);
            border: 1px solid rgba(99, 102, 241, 0.36);
            border-radius: 999px;
            padding: 3px 11px;
            display: inline-block;
            margin-right: 6px;
        }

        .cyan-pill {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px;
            font-weight: 600;
            color: #67E8F9 !important;
            background: rgba(6, 182, 212, 0.14);
            border: 1px solid rgba(6, 182, 212, 0.36);
            border-radius: 999px;
            padding: 3px 11px;
            display: inline-block;
            margin: 4px 4px 0 0;
        }

        .metrics-wrap {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }

        .metric-tile {
            background: rgba(8, 12, 24, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 16px;
            padding: 11px 18px;
            min-width: 96px;
            text-align: center;
        }

        .metric-num {
            font-size: 1.4rem;
            font-weight: 800;
            background: linear-gradient(135deg, #818CF8 0%, #22D3EE 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            line-height: 1.2;
        }

        .metric-lbl {
            font-size: 11px;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-top: 2px;
        }

        .active-file-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(6, 182, 212, 0.28);
            border-left: 3px solid #22D3EE;
            border-radius: 12px;
            padding: 11px 13px;
            margin-bottom: 10px;
        }

        .studio-welcome {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.85), rgba(9, 14, 28, 0.92));
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 22px;
            padding: 36px 24px;
            text-align: center;
            margin-bottom: 18px;
        }

        .glass-feature {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.12);
            border-radius: 16px;
            padding: 18px;
            height: 100%;
        }

        .evidence-box {
            background: rgba(15, 23, 42, 0.86);
            border: 1px solid rgba(99, 102, 241, 0.24);
            border-radius: 16px;
            padding: 15px 18px;
            margin-bottom: 12px;
        }

        .evidence-text {
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            line-height: 1.6;
            color: #E2E8F0;
            background: rgba(6, 9, 19, 0.82);
            border: 1px solid rgba(148, 163, 184, 0.1);
            border-radius: 10px;
            padding: 12px;
            margin-top: 10px;
            white-space: pre-wrap;
        }

        .stButton > button {
            background: linear-gradient(135deg, #4F46E5 0%, #0891B2 100%);
            color: #FFFFFF !important;
            border: 1px solid rgba(165, 180, 252, 0.25);
            border-radius: 11px;
            font-weight: 600;
            padding: 0.45rem 1rem;
            box-shadow: 0 6px 18px rgba(79, 70, 229, 0.28);
            transition: all 0.2s ease;
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%);
            box-shadow: 0 8px 24px rgba(6, 182, 212, 0.35);
            transform: translateY(-1px);
        }

        [data-testid="stChatMessage"] {
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 14px 18px;
            margin-bottom: 10px;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.72);
            padding: 6px;
            border-radius: 14px;
            border: 1px solid rgba(148, 163, 184, 0.12);
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 8px 18px;
            color: #94A3B8;
            font-weight: 600;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(79, 70, 229, 0.28), rgba(8, 145, 178, 0.28)) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(103, 232, 249, 0.32);
        }

        /* ── Global Readability Fix (Overrides Streamlit Light Theme) ── */
        .stApp p,
        .stApp span,
        .stApp li,
        .stApp label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4,
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4,
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] span,
        [data-testid="stChatMessage"] strong,
        [data-testid="stChatMessage"] div {
            color: #F1F5F9 !important;
        }

        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p {
            color: #CBD5E1 !important;
        }

        /* ── File Uploader Box Dark Mode Fix ── */
        [data-testid="stFileUploader"] section {
            background-color: #0F172A !important;
            border: 1px dashed rgba(34, 211, 238, 0.45) !important;
            border-radius: 12px !important;
        }

        [data-testid="stFileUploader"] section button {
            background-color: #1E293B !important;
            color: #F8FAFC !important;
            border: 1px solid rgba(148, 163, 184, 0.35) !important;
        }

        /* ── Chat Input & Text Box Fix (Clear Text + Cursor) ── */
        input,
        textarea,
        [data-testid="stChatInput"] textarea {
            color: #F8FAFC !important;
            background-color: #0F172A !important;
            caret-color: #22D3EE !important;
            font-size: 16px !important;
            line-height: 1.5 !important;
            -webkit-text-fill-color: #F8FAFC !important;
        }

        input::placeholder,
        textarea::placeholder,
        [data-testid="stChatInput"] textarea::placeholder {
            color: #94A3B8 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #94A3B8 !important;
        }

        [data-testid="stChatInput"] {
            background-color: #0F172A !important;
            border: 1px solid rgba(99, 102, 241, 0.35) !important;
            border-radius: 14px !important;
        }

        #MainMenu, footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Configuration ──────────────────────────────────────────────────────────────
DEFAULT_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_EMBED_MODEL = "models/gemini-embedding-001"
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "3"))
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
ALLOWED_TYPES = ["pdf", "txt", "png", "jpg", "jpeg", "bmp", "tiff", "webp"]

api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
env_chat_model = (os.getenv("GEMINI_MODEL") or DEFAULT_CHAT_MODEL).strip()

if not api_key:
    st.error("`GEMINI_API_KEY` `.env` ya environment variables mein nahi mili.")
    st.stop()

if genai is None:
    st.error("`google-genai` install nahi hai. Run karein: `pip install google-genai`")
    st.stop()


# ── Read-Aloud Speech Helper ──────────────────────────────────────────────────
def _clean_text_for_speech(raw_text: str) -> str:
    cleaned = re.sub(r"```.*?```", " ", raw_text, flags=re.DOTALL)
    cleaned = re.sub(r"[#*_`~>\[\]]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:4000]


def render_read_aloud_bar(text: str, msg_idx: int) -> None:
    spoken_text = _clean_text_for_speech(text)
    if not spoken_text:
        return
    payload = json.dumps(spoken_text)
    widget_html = f"""
    <div style="display:flex; align-items:center; gap:8px; margin-top:8px;">
        <button id="play_{msg_idx}" onclick="startSpeech_{msg_idx}()"
            style="background:rgba(99,102,241,0.18); color:#E0E7FF; border:1px solid rgba(129,140,248,0.45);
                   border-radius:8px; padding:4px 11px; font-size:12px; font-weight:600; cursor:pointer;">
            🔊 Read Answer
        </button>
        <button id="stop_{msg_idx}" onclick="stopSpeech_{msg_idx}()"
            style="background:rgba(15,23,42,0.85); color:#94A3B8; border:1px solid rgba(148,163,184,0.25);
                   border-radius:8px; padding:4px 10px; font-size:12px; font-weight:600; cursor:pointer;">
            ⏹ Stop
        </button>
        <span id="status_{msg_idx}" style="font-size:11px; color:#67E8F9; font-family:monospace;"></span>
    </div>
    <script>
        function stopSpeech_{msg_idx}() {{
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
            }}
            var stEl = document.getElementById("status_{msg_idx}");
            if (stEl) stEl.textContent = "";
        }}
        function startSpeech_{msg_idx}() {{
            if (!('speechSynthesis' in window)) {{
                var stEl = document.getElementById("status_{msg_idx}");
                if (stEl) stEl.textContent = "Browser speech not supported";
                return;
            }}
            window.speechSynthesis.cancel();
            var utter = new SpeechSynthesisUtterance({payload});
            utter.rate = 1.0;
            utter.pitch = 1.0;
            var stEl = document.getElementById("status_{msg_idx}");
            utter.onstart = function() {{ if (stEl) stEl.textContent = "Speaking..."; }};
            utter.onend = function() {{ if (stEl) stEl.textContent = ""; }};
            utter.onerror = function() {{ if (stEl) stEl.textContent = ""; }};
            window.speechSynthesis.speak(utter);
        }}
    </script>
    """
    components.html(widget_html, height=40)


# ── Embeddings Wrapper (Fast Local First, Gemini Paced Fallback) ───────────────
class HybridFastEmbeddings(Embeddings):
    """Uses local embeddings if available, otherwise rate-paced Gemini embeddings."""

    def __init__(self, gemini_key: str, embed_model_name: str):
        self.gemini_key = gemini_key
        self.embed_model_name = embed_model_name
        self.mode = "gemini-paced"
        self._local_model: Any = None
        self._gemini_embedder: Any = None

        try:
            from langchain_community.embeddings import FastEmbedEmbeddings

            self._local_model = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")
            self.mode = "local-fastembed"
            return
        except Exception:
            pass

        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            self._local_model = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
            self.mode = "local-hf"
            return
        except Exception:
            pass

        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        self._gemini_embedder = GoogleGenerativeAIEmbeddings(
            model=self.embed_model_name,
            google_api_key=self.gemini_key,
        )
        self.mode = "gemini-paced"

    @staticmethod
    def _retry_wait(err_text: str, attempt: int) -> float:
        m = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", err_text, re.IGNORECASE)
        if m:
            return max(5.0, float(m.group(1)) + 2.0)
        return min(60.0, float(20 * (attempt + 1)))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._local_model is not None:
            return self._local_model.embed_documents(texts)

        vectors: list[list[float]] = []
        batch_size = 5
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            for attempt in range(5):
                try:
                    vectors.extend(self._gemini_embedder.embed_documents(batch))
                    break
                except Exception as exc:
                    msg = str(exc)
                    if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 4:
                        time.sleep(self._retry_wait(msg, attempt))
                        continue
                    raise
            if start + batch_size < len(texts):
                time.sleep(3.0)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if self._local_model is not None:
            return self._local_model.embed_query(text)
        for attempt in range(5):
            try:
                return self._gemini_embedder.embed_query(text)
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 4:
                    time.sleep(self._retry_wait(msg, attempt))
                    continue
                raise
        return []


@st.cache_resource
def get_gemini_client(key: str):
    return genai.Client(api_key=key)


@st.cache_resource
def get_embeddings(key: str) -> HybridFastEmbeddings:
    embed_name = (os.getenv("GEMINI_EMBEDDING_MODEL") or DEFAULT_EMBED_MODEL).strip()
    return HybridFastEmbeddings(gemini_key=key, embed_model_name=embed_name)


@st.cache_resource
def get_ocr_reader():
    try:
        import easyocr

        return easyocr.Reader(["en"], gpu=False, verbose=False)
    except Exception:
        return None


gemini_client = get_gemini_client(api_key)
embedder = get_embeddings(api_key)


# ── Ingestion, Retrieval & Generation ──────────────────────────────────────────
def extract_and_chunk(file_path: str, original_name: str) -> tuple[list[Document], str]:
    ext = Path(file_path).suffix.lower()
    raw_docs: list[Document] = []
    kind = "Document"

    if ext == ".pdf":
        kind = "PDF"
        try:
            from pypdf import PdfReader

            reader = PdfReader(file_path)
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    raw_docs.append(
                        Document(page_content=txt, metadata={"source": original_name, "page": idx})
                    )
        except Exception:
            from langchain_community.document_loaders import PyPDFLoader

            raw_docs = PyPDFLoader(file_path).load()
            for d in raw_docs:
                d.metadata["source"] = original_name

    elif ext == ".txt":
        kind = "Text"
        txt = Path(file_path).read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            raw_docs = [Document(page_content=txt, metadata={"source": original_name})]

    elif ext in IMAGE_EXTS:
        kind = "OCR Image"
        reader = get_ocr_reader()
        if reader is None:
            raise RuntimeError("Image OCR ke liye `easyocr` install karein: `pip install easyocr`")
        lines = reader.readtext(file_path, detail=0, paragraph=True)
        txt = "\n".join(str(x).strip() for x in lines if str(x).strip())
        if txt:
            raw_docs = [Document(page_content=txt, metadata={"source": original_name})]

    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if not raw_docs:
        return [], kind

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max(400, CHUNK_SIZE),
        chunk_overlap=max(0, min(CHUNK_OVERLAP, CHUNK_SIZE // 4)),
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = [c for c in splitter.split_documents(raw_docs) if c.page_content.strip()]
    for c in chunks:
        c.metadata["source"] = original_name
    return chunks, kind


def retrieve_relevant(question: str, store: FAISS | None) -> list[dict[str, Any]]:
    if store is None or not question.strip():
        return []
    hits = store.similarity_search_with_score(question.strip(), k=TOP_K)
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for doc, score in hits:
        src = str(doc.metadata.get("source", "Document"))
        txt = (doc.page_content or "").strip()
        if not txt or txt in seen:
            continue
        seen.add(txt)
        out.append({"text": txt, "source": src, "score": float(score)})
    return out


def generate_grounded_answer(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, Any]],
    model_name: str,
) -> str:
    if chunks:
        ctx = "\n\n---\n\n".join(
            f"[Excerpt {i} | File: {c['source']}]\n{c['text']}"
            for i, c in enumerate(chunks, start=1)
        )
    else:
        ctx = "No matching context found in the currently loaded file(s)."

    recent = history[-4:] if history else []
    hist_txt = "\n".join(
        f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in recent
    ) or "Fresh document session."

    sys_instruction = (
        "You are AetherMind, a fast and accurate document Q&A assistant. "
        "Answer ONLY using the provided context from the currently active uploaded file(s). "
        "Keep answers concise, clear, and cite the source filename when stating facts. "
        "If the answer is not in the current file context, state clearly that it is not found in the active file."
    )
    prompt = f"History:\n{hist_txt}\n\nContext:\n{ctx}\n\nQuestion:\n{question}"

    cfg = None
    if types is not None and hasattr(types, "GenerateContentConfig"):
        cfg = types.GenerateContentConfig(
            system_instruction=sys_instruction,
            temperature=0.2,
            max_output_tokens=600,
        )

    resp = gemini_client.models.generate_content(model=model_name, contents=prompt, config=cfg)
    return getattr(resp, "text", None) or str(resp)


# ── Session State & Clean New-File Reset ───────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "store": None,
        "docs": [],
        "chunks": [],
        "queued_q": None,
        "model": env_chat_model,
        "session_id": 1,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def start_fresh_file_session():
    """Clear old questions, old answers, old chunks, and old vector index for new file(s)."""
    st.session_state.messages = []
    st.session_state.store = None
    st.session_state.docs = []
    st.session_state.chunks = []
    st.session_state.queued_q = None
    st.session_state.session_id = st.session_state.get("session_id", 1) + 1


init_state()


def run_turn(question: str):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.spinner("Reading active file chunks & generating reply..."):
        try:
            chunks = retrieve_relevant(question, st.session_state.store)
            answer = generate_grounded_answer(
                question, chunks, st.session_state.messages[:-1], st.session_state.model
            )
            sources = sorted({c["source"] for c in chunks})
        except Exception as exc:
            answer = f"Error: {exc}"
            chunks = []
            sources = []

    st.session_state.chunks = chunks
    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})


# ── Left Sidebar: Clean File Upload & Workspace Controls ───────────────────────
with st.sidebar:
    st.markdown("### ✦ AetherMind Studio")
    st.caption("Nayi file index karne par purane sawal-jawab aur purana index khud clear ho jayega.")

    model_input = st.text_input("Gemini Model", value=st.session_state.model)
    st.session_state.model = model_input.strip() or DEFAULT_CHAT_MODEL

    uploader_key = f"file_uploader_{st.session_state.session_id}"
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or Image",
        type=ALLOWED_TYPES,
        accept_multiple_files=True,
        key=uploader_key,
        label_visibility="collapsed",
    )

    if st.button("✦ Load & Index New File", use_container_width=True):
        if not uploaded:
            st.warning("Pehle kam az kam aik file select karein.")
        else:
            start_fresh_file_session()
            bar = st.progress(0, text="Preparing clean workspace...")
            indexed_ok = 0

            for idx, uf in enumerate(uploaded):
                bar.progress(idx / len(uploaded), text=f"Indexing {uf.name}...")
                ext = Path(uf.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext or ".tmp") as tmp:
                    tmp.write(uf.getvalue())
                    tmp_path = tmp.name

                try:
                    chunks, kind = extract_and_chunk(tmp_path, uf.name)
                    if not chunks:
                        st.warning(f"{uf.name}: Koi readable text nahi mila.")
                        continue

                    if st.session_state.store is None:
                        st.session_state.store = FAISS.from_documents(chunks, embedder)
                    else:
                        added = FAISS.from_documents(chunks, embedder)
                        st.session_state.store.merge_from(added)

                    st.session_state.docs.append(
                        {"name": uf.name, "chunks": len(chunks), "kind": kind}
                    )
                    indexed_ok += 1
                except Exception as exc:
                    st.error(f"{uf.name}: {exc}")
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

            bar.progress(1.0, text="New session ready!")
            if indexed_ok:
                st.rerun()

    if st.session_state.docs:
        st.divider()
        st.markdown("#### Active File(s)")
        for d in st.session_state.docs:
            st.markdown(
                f"""
                <div class="active-file-card">
                    <div style="font-size:13px; font-weight:700; color:#F8FAFC;">{html.escape(d['name'])}</div>
                    <div style="font-family:'JetBrains Mono', monospace; font-size:11px; color:#67E8F9; margin-top:3px;">
                        {html.escape(d['kind'])} • {d['chunks']} chunks
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Clear Q&A", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chunks = []
            st.rerun()
    with c2:
        if st.button("New UI Reset", use_container_width=True):
            start_fresh_file_session()
            st.rerun()


# ── Main Top Header ────────────────────────────────────────────────────────────
file_cnt = len(st.session_state.docs)
chunk_cnt = sum(d["chunks"] for d in st.session_state.docs)
q_cnt = len(st.session_state.messages) // 2
active_label = ", ".join(d["name"] for d in st.session_state.docs) if st.session_state.docs else "No File Loaded"

st.markdown(
    f"""
    <div class="aurora-header">
        <div>
            <span class="aurora-pill">✦ {html.escape(embedder.mode)}</span>
            <span class="aurora-pill">⚡ {html.escape(st.session_state.model)}</span>
            <h1 class="aurora-title">AetherMind RAG Studio</h1>
            <div style="color:#94A3B8; font-size:13px;">
                Active Workspace: <strong style="color:#E2E8F0;">{html.escape(active_label)}</strong>
            </div>
        </div>
        <div class="metrics-wrap">
            <div class="metric-tile">
                <div class="metric-num">{file_cnt}</div>
                <div class="metric-lbl">Active Files</div>
            </div>
            <div class="metric-tile">
                <div class="metric-num">{chunk_cnt}</div>
                <div class="metric-lbl">Chunks</div>
            </div>
            <div class="metric-tile">
                <div class="metric-num">{q_cnt}</div>
                <div class="metric-lbl">Questions</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Main Workspace Tabs ────────────────────────────────────────────────────────
tab_qa, tab_sources = st.tabs(["💬 File Q&A Workspace", "🔍 Retrieved Excerpts"])

with tab_qa:
    if not st.session_state.docs:
        st.markdown(
            """
            <div class="studio-welcome">
                <div style="font-size: 38px; margin-bottom: 10px;">✦</div>
                <h3 style="margin: 0 0 8px 0; color: #F8FAFC;">Clean Document Workspace Ready</h3>
                <p style="color:#94A3B8; max-width:540px; margin:0 auto; font-size:14px; line-height:1.6;">
                    Sidebar se apni file (PDF, TXT ya Image) upload karein aur
                    <strong style="color:#67E8F9;">Load &amp; Index New File</strong> par click karein.
                    Jab bhi nayi file load karenge, purane sawal-jawab khud saaf ho jayenge.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        f1, f2, f3 = st.columns(3)
        with f1:
            st.markdown(
                """
                <div class="glass-feature">
                    <div style="color:#818CF8; font-weight:700; font-size:14px; margin-bottom:6px;">01. Fresh File Isolation</div>
                    <div style="color:#94A3B8; font-size:12.5px; line-height:1.55;">
                        Har nayi file ke saath purani chat aur purane chunks hat kar naya clean dashboard khulta hai.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f2:
            st.markdown(
                """
                <div class="glass-feature">
                    <div style="color:#22D3EE; font-weight:700; font-size:14px; margin-bottom:6px;">02. Fast Multi-Format OCR</div>
                    <div style="color:#94A3B8; font-size:12.5px; line-height:1.55;">
                        PDFs, text files, aur images ka text tezi se extract aur chunk karta hai.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with f3:
            st.markdown(
                """
                <div class="glass-feature">
                    <div style="color:#A5B4FC; font-weight:700; font-size:14px; margin-bottom:6px;">03. Source-Backed Replies</div>
                    <div style="color:#94A3B8; font-size:12.5px; line-height:1.55;">
                        Har jawab ke neeche source badges aur exact retrieved passages dekhein.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        if not st.session_state.messages:
            s1, s2, s3 = st.columns(3)
            with s1:
                if st.button("📌 File Summary", use_container_width=True):
                    st.session_state.queued_q = "Summarize the newly loaded document clearly and concisely."
            with s2:
                if st.button("🔑 Key Highlights", use_container_width=True):
                    st.session_state.queued_q = "List the most important points, facts, and dates from this file."
            with s3:
                if st.button("❓ Study Questions", use_container_width=True):
                    st.session_state.queued_q = "Create 5 key questions and answers based strictly on this document."

        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant":
                    if msg.get("sources"):
                        badges = "".join(
                            f'<span class="cyan-pill">📄 {html.escape(src)}</span>'
                            for src in msg["sources"]
                        )
                        st.markdown(badges, unsafe_allow_html=True)
                    render_read_aloud_bar(msg["content"], idx)

        typed_q = st.chat_input("Is file ke baray mein apna sawal likhein...")
        active_q = st.session_state.queued_q or typed_q
        if st.session_state.queued_q:
            st.session_state.queued_q = None

        if active_q:
            run_turn(active_q)
            st.rerun()

with tab_sources:
    if not st.session_state.chunks:
        st.info("Active file se sawal poochein — yahan exact retrieved excerpts aur relevance scores nazar aayenge.")
    else:
        for idx, item in enumerate(st.session_state.chunks, start=1):
            match_pct = int(max(0, min(100, (1 - item["score"]) * 100)))
            st.markdown(
                f"""
                <div class="evidence-box">
                    <span class="cyan-pill">Excerpt #{idx} • {html.escape(item['source'])}</span>
                    <span class="aurora-pill">Relevance: {match_pct}%</span>
                    <div class="evidence-text">{html.escape(item['text'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
