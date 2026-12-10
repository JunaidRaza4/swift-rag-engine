"""
Semantic Retrieval Engine
Queries FAISS or Pinecone vector stores, deduplicates passages, and applies source filters.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import TOP_K
from vector_store import load_vector_store


def retrieve_chunks(
    query: str,
    vectorstore: Any = None,
    top_k: int = TOP_K,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve top matching passages as dictionaries:
        {"text": str, "source": str, "score": float}
    """
    if not query or not query.strip():
        return []

    active_store = vectorstore if vectorstore is not None else load_vector_store()
    if active_store is None:
        return []

    search_limit = max(top_k * 2, top_k)
    scored_docs = active_store.similarity_search_with_score(query.strip(), k=search_limit)

    matched_items: list[dict[str, Any]] = []
    seen_passages: set[str] = set()

    for doc, raw_score in scored_docs:
        passage = (doc.page_content or "").strip()
        if not passage:
            continue

        raw_source = str(doc.metadata.get("source", "unknown"))
        clean_source = os.path.basename(raw_source)

        if source_filter and source_filter.lower() not in clean_source.lower():
            continue

        if passage in seen_passages:
            continue
        seen_passages.add(passage)

        matched_items.append(
            {
                "text": passage,
                "source": clean_source,
                "score": float(raw_score) if raw_score is not None else 0.0,
            }
        )

        if len(matched_items) >= top_k:
            break

    return matched_items


def retrieve_text_only(
    query: str,
    vectorstore: Any = None,
    top_k: int = TOP_K,
    source_filter: str | None = None,
) -> list[str]:
    """Return only the text strings from retrieved chunks."""
    results = retrieve_chunks(
        query=query,
        vectorstore=vectorstore,
        top_k=top_k,
        source_filter=source_filter,
    )
    return [entry["text"] for entry in results]