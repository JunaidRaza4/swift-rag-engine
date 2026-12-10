"""
Fast Document & Optical Character Recognition (OCR) Pipeline
Optimizes chunking speed for large files (e.g., 10-20 MB PDFs) and caches OCR reader.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tiff",
    ".tif",
    ".webp",
}

_OCR_READER: Any = None
_TEXT_SPLITTER: RecursiveCharacterTextSplitter | None = None
_SPLITTER_KEY: tuple[int, int] | None = None


def _get_ocr_reader() -> Any:
    """Lazily initialize and cache EasyOCR reader once per process."""
    global _OCR_READER
    if _OCR_READER is None:
        try:
            import easyocr
        except ImportError as exc:
            raise ImportError(
                "EasyOCR is required for image ingestion. Install with: pip install easyocr"
            ) from exc
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


def _get_splitter() -> RecursiveCharacterTextSplitter:
    """Reuse splitter instance when CHUNK_SIZE and CHUNK_OVERLAP remain unchanged."""
    global _TEXT_SPLITTER, _SPLITTER_KEY
    effective_size = max(400, int(CHUNK_SIZE))
    effective_overlap = max(0, min(int(CHUNK_OVERLAP), effective_size // 4))
    current_key = (effective_size, effective_overlap)

    if _TEXT_SPLITTER is None or _SPLITTER_KEY != current_key:
        _TEXT_SPLITTER = RecursiveCharacterTextSplitter(
            chunk_size=effective_size,
            chunk_overlap=effective_overlap,
            separators=["\n\n", "\n", " ", ""],
            length_function=len,
        )
        _SPLITTER_KEY = current_key
    return _TEXT_SPLITTER


def _extract_pdf_pages(target_path: str) -> list[Document]:
    """Extract non-empty text page-by-page from a PDF document quickly."""
    pdf_reader = PyPDFLoader(target_path)
    pages = pdf_reader.load()
    non_empty_pages: list[Document] = []
    for page in pages:
        cleaned = (page.page_content or "").strip()
        if cleaned:
            page.page_content = cleaned
            non_empty_pages.append(page)
    return non_empty_pages


def _extract_plain_text(target_path: str) -> list[Document]:
    """Read text from a .txt file efficiently."""
    raw_content = Path(target_path).read_text(encoding="utf-8", errors="ignore").strip()
    if not raw_content:
        return []
    return [
        Document(
            page_content=raw_content,
            metadata={"source": target_path, "modality": "text"},
        )
    ]


def _extract_image_text(target_path: str) -> list[Document]:
    """Run OCR on an image file using cached EasyOCR reader."""
    ocr = _get_ocr_reader()
    detected_lines = ocr.readtext(target_path, detail=0, paragraph=True)
    merged_text = "\n".join(str(line).strip() for line in detected_lines if str(line).strip())

    if not merged_text:
        return []

    return [
        Document(
            page_content=merged_text,
            metadata={"source": target_path, "modality": "ocr"},
        )
    ]


def _split_into_segments(raw_docs: list[Document]) -> list[Document]:
    """Split raw documents into chunks quickly without per-chunk Python overhead."""
    if not raw_docs:
        return []

    splitter = _get_splitter()
    return splitter.split_documents(raw_docs)


def ingest(file_path: str) -> list[Document]:
    """Ingest a single file (.pdf, .txt, or image) and return non-empty Document chunks."""
    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        loaded_docs = _extract_pdf_pages(file_path)
    elif extension == ".txt":
        loaded_docs = _extract_plain_text(file_path)
    elif extension in IMAGE_EXTENSIONS:
        loaded_docs = _extract_image_text(file_path)
    else:
        raise ValueError(f"Unsupported file format '{extension}' for file: {file_path}")

    return _split_into_segments(loaded_docs)


def ingest_multiple(file_paths: list[str]) -> list[Document]:
    """Ingest multiple files and attach clean base filenames to each chunk's metadata."""
    combined_segments: list[Document] = []
    seen_paths: set[str] = set()

    for path in file_paths:
        norm_path = os.path.abspath(path)
        if norm_path in seen_paths:
            continue
        seen_paths.add(norm_path)

        try:
            file_segments = ingest(path)
            base_filename = os.path.basename(path)
            for seg in file_segments:
                seg.metadata["source"] = base_filename
            combined_segments.extend(file_segments)
        except Exception as err:
            logger.warning("Skipping '%s' due to ingestion error: %s", path, err)

    return combined_segments