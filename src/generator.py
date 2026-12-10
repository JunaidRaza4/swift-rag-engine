"""
Response Synthesis Module
Generates grounded answers via Groq chat models using retrieved chunks and recent chat history.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import GROQ_MODEL, MAX_HISTORY_TURNS

GROUNDING_INSTRUCTIONS = """You are a precise document-grounded analyst.

Follow these rules strictly:
1. Rely solely on the supplied Evidence Context to answer factual questions.
2. If the Evidence Context lacks the answer, reply clearly: "I could not find this information in the provided document(s)."
3. Format answers cleanly with short paragraphs, bullet points, or numbered steps when helpful.
4. Cite the corresponding source filename whenever referencing facts from a passage.
5. Use prior chat turns only to resolve follow-up references while keeping facts grounded in Evidence Context."""


def _format_memory_turns(chat_history: list[dict[str, str]]) -> list[BaseMessage]:
    """Convert recent user/assistant dictionaries into LangChain message objects."""
    if not chat_history or MAX_HISTORY_TURNS <= 0:
        return []

    window_size = MAX_HISTORY_TURNS * 2
    recent_entries = chat_history[-window_size:]
    converted: list[BaseMessage] = []

    for entry in recent_entries:
        role = entry.get("role")
        content = (entry.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "assistant":
            converted.append(AIMessage(content=content))

    return converted


def _format_evidence_context(chunks: list[dict[str, Any]]) -> str:
    """Build a readable context block from retrieved chunk dictionaries."""
    if not chunks:
        return "No matching evidence passages were retrieved."

    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source_name = chunk.get("source", "unknown")
        passage_text = chunk.get("text", "")
        formatted_blocks.append(f"[Excerpt {idx} | File: {source_name}]\n{passage_text}")

    return "\n\n====================\n\n".join(formatted_blocks)


def generate_answer(
    query: str,
    chunks: list[dict[str, Any]],
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    """Generate a grounded response from Groq using evidence chunks and conversation memory."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY is missing from environment variables.")

    llm = ChatGroq(
        api_key=groq_api_key,
        model_name=GROQ_MODEL,
        temperature=0.3,
        max_tokens=1500,
    )

    evidence_block = _format_evidence_context(chunks)
    messages: list[BaseMessage] = [SystemMessage(content=GROUNDING_INSTRUCTIONS)]

    if chat_history:
        messages.extend(_format_memory_turns(chat_history))

    user_payload = (
        f"Evidence Context:\n{evidence_block}\n\n"
        f"User Question:\n{query}\n\n"
        "Grounded Answer:"
    )
    messages.append(HumanMessage(content=user_payload))

    ai_response = llm.invoke(messages)
    return str(ai_response.content)