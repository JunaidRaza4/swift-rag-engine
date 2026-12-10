"""
Vector Index Manager (Rate-Limit Safe Gemini Embeddings)
Paces embedding requests strictly under Gemini Free Tier per-minute limits,
handles 429 retryDelay automatically, and persists FAISS/Pinecone stores.
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env", override=True)

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import (
    FAISS_INDEX_PATH,
    PINECONE_API_KEY,
    PINECONE_DIMENSION,
    PINECONE_INDEX_NAME,
    USE_PINECONE,
)

DEFAULT_GEMINI_EMBEDDING_MODEL = "models/gemini-embedding-001"
DEFAULT_MICRO_BATCH_SIZE = 5
DEFAULT_CALL_DELAY_SEC = 3.5
MAX_RETRIES = 6

_CACHED_EMBEDDINGS: GoogleGenerativeAIEmbeddings | None = None


def _clean_secret(value: str | None) -> str:
    """Strip whitespace and surrounding quotes from an environment secret."""
    if not value:
        return ""
    return value.strip().strip('"').strip("'").strip()


def _parse_retry_seconds(error_msg: str, attempt: int) -> float:
    """Extract retryDelay from Gemini 429 response or compute safe backoff."""
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", error_msg, re.IGNORECASE)
    if match:
        return max(5.0, float(match.group(1)) + 3.0)

    proto_match = re.search(r"retryDelay['\"]?\s*:\s*['\"]?([0-9]+)s", error_msg)
    if proto_match:
        return max(5.0, float(proto_match.group(1)) + 3.0)

    return min(75.0, float(45 * (attempt + 1)))


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect 429 or RESOURCE_EXHAUSTED quota errors."""
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower()


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """Create and cache a GoogleGenerativeAIEmbeddings client using GEMINI_API_KEY."""
    global _CACHED_EMBEDDINGS
    if _CACHED_EMBEDDINGS is None:
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        gemini_key = _clean_secret(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
        if not gemini_key:
            raise ValueError(
                "GEMINI_API_KEY nahi mili. Apni root .env file mein GEMINI_API_KEY=your_key add karein."
            )
        embed_model = (
            _clean_secret(os.getenv("GEMINI_EMBEDDING_MODEL"))
            or DEFAULT_GEMINI_EMBEDDING_MODEL
        )
        _CACHED_EMBEDDINGS = GoogleGenerativeAIEmbeddings(
            model=embed_model,
            google_api_key=gemini_key,
        )
    return _CACHED_EMBEDDINGS


def _embed_texts_paced(
    texts: list[str],
    embedder: GoogleGenerativeAIEmbeddings,
    micro_batch_size: int,
    call_delay: float,
) -> list[list[float]]:
    """Embed text strings in small micro-batches with pacing and automatic 429 retry."""
    vectors: list[list[float]] = []
    total = len(texts)

    for start in range(0, total, micro_batch_size):
        batch_texts = texts[start : start + micro_batch_size]

        for attempt in range(MAX_RETRIES):
            try:
                batch_vecs = embedder.embed_documents(batch_texts)
                vectors.extend(batch_vecs)
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < MAX_RETRIES - 1:
                    wait_sec = _parse_retry_seconds(str(exc), attempt)
                    time.sleep(wait_sec)
                    continue
                raise

        if call_delay > 0 and (start + micro_batch_size) < total:
            time.sleep(call_delay)

    return vectors


def _docs_to_faiss(
    docs: list[Document],
    embedder: GoogleGenerativeAIEmbeddings,
    micro_batch_size: int,
    call_delay: float,
) -> FAISS:
    """Compute embeddings with rate pacing and build a FAISS store."""
    texts = [d.page_content for d in docs]
    metadatas = [d.metadata or {} for d in docs]
    embeddings = _embed_texts_paced(
        texts=texts,
        embedder=embedder,
        micro_batch_size=micro_batch_size,
        call_delay=call_delay,
    )
    text_embedding_pairs = list(zip(texts, embeddings))
    return FAISS.from_embeddings(
        text_embeddings=text_embedding_pairs,
        embedding=embedder,
        metadatas=metadatas,
    )


def _save_faiss_locally(store: FAISS) -> None:
    """Ensure target directory exists and persist FAISS index to disk."""
    index_dir = os.path.dirname(FAISS_INDEX_PATH)
    if index_dir:
        os.makedirs(index_dir, exist_ok=True)
    store.save_local(FAISS_INDEX_PATH)


def create_faiss_store(chunks: list[Document]) -> FAISS:
    """Build a new FAISS index from Document chunks and save locally."""
    if not chunks:
        raise ValueError("Cannot create FAISS index from an empty chunk list.")
    return add_chunks_to_faiss(chunks, existing_store=None)


def load_faiss_store() -> FAISS | None:
    """Load an existing FAISS index from disk if present."""
    if not os.path.exists(FAISS_INDEX_PATH):
        return None
    embedder = get_embedding_model()
    return FAISS.load_local(
        FAISS_INDEX_PATH,
        embedder,
        allow_dangerous_deserialization=True,
    )


def faiss_index_exists() -> bool:
    """Return True if a local FAISS index directory exists."""
    return os.path.exists(FAISS_INDEX_PATH)


def add_chunks_to_faiss(
    new_chunks: list[Document],
    existing_store: FAISS | None,
) -> FAISS:
    """Append new Document chunks into FAISS in paced groups with checkpoint saves."""
    if not new_chunks:
        if existing_store is not None:
            return existing_store
        raise ValueError("No new chunks provided to add to FAISS.")

    embedder = get_embedding_model()
    micro_batch = max(1, int(os.getenv("EMBED_BATCH_SIZE", DEFAULT_MICRO_BATCH_SIZE)))
    call_delay = max(0.0, float(os.getenv("EMBED_BATCH_DELAY", DEFAULT_CALL_DELAY_SEC)))
    group_size = max(micro_batch, micro_batch * 4)

    current_store = existing_store
    for idx in range(0, len(new_chunks), group_size):
        group_docs = new_chunks[idx : idx + group_size]
        group_store = _docs_to_faiss(
            docs=group_docs,
            embedder=embedder,
            micro_batch_size=micro_batch,
            call_delay=call_delay,
        )
        if current_store is None:
            current_store = group_store
        else:
            current_store.merge_from(group_store)

        _save_faiss_locally(current_store)

    assert current_store is not None
    return current_store


def _get_pinecone_store() -> Any:
    """Initialize Pinecone index if needed and return a LangChain PineconeVectorStore."""
    try:
        from langchain_pinecone import PineconeVectorStore
        from pinecone import Pinecone, ServerlessSpec
    except ImportError as exc:
        raise ImportError(
            "Install Pinecone dependencies with: pip install pinecone-client langchain-pinecone"
        ) from exc

    effective_key = _clean_secret(PINECONE_API_KEY or os.getenv("PINECONE_API_KEY"))
    if not effective_key:
        raise ValueError("PINECONE_API_KEY missing ya invalid hai.")

    pc_client = Pinecone(api_key=effective_key)
    active_indexes = {idx.name for idx in pc_client.list_indexes()}

    if PINECONE_INDEX_NAME not in active_indexes:
        pc_client.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=PINECONE_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )

    embedder = get_embedding_model()
    return PineconeVectorStore(
        index_name=PINECONE_INDEX_NAME,
        embedding=embedder,
    )


def create_pinecone_store(chunks: list[Document]) -> Any:
    """Upsert Document chunks into Pinecone in paced micro-batches with retry."""
    if not chunks:
        raise ValueError("Cannot push empty chunks to Pinecone.")

    cloud_store = _get_pinecone_store()
    embedder = get_embedding_model()
    micro_batch = max(1, int(os.getenv("EMBED_BATCH_SIZE", DEFAULT_MICRO_BATCH_SIZE)))
    call_delay = max(0.0, float(os.getenv("EMBED_BATCH_DELAY", DEFAULT_CALL_DELAY_SEC)))

    for start in range(0, len(chunks), micro_batch):
        batch_docs = chunks[start : start + micro_batch]
        texts = [d.page_content for d in batch_docs]
        metadatas = [d.metadata or {} for d in batch_docs]
        vecs = _embed_texts_paced(
            texts=texts,
            embedder=embedder,
            micro_batch_size=micro_batch,
            call_delay=0.0,
        )

        for attempt in range(MAX_RETRIES):
            try:
                cloud_store.add_embeddings(texts=texts, embeddings=vecs, metadatas=metadatas)
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < MAX_RETRIES - 1:
                    time.sleep(_parse_retry_seconds(str(exc), attempt))
                    continue
                raise

        if call_delay > 0 and (start + micro_batch) < len(chunks):
            time.sleep(call_delay)

    return cloud_store


def create_vector_store(chunks: list[Document], existing_store: Any = None) -> Any:
    """Unified entry point to create or extend FAISS or Pinecone vector store."""
    if USE_PINECONE:
        return create_pinecone_store(chunks)
    return add_chunks_to_faiss(chunks, existing_store)


def load_vector_store() -> Any:
    """Unified entry point to load the configured vector store."""
    if USE_PINECONE:
        return _get_pinecone_store()
    return load_faiss_store()


def index_exists() -> bool:
    """Check whether the configured vector store is available."""
    if USE_PINECONE:
        return bool(_clean_secret(PINECONE_API_KEY or os.getenv("PINECONE_API_KEY")))
    return faiss_index_exists()