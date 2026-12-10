✦ AetherMind RAG Studio

A fast, source-grounded document intelligence and Q&A studio built with Streamlit, FAISS, FastEmbed, and Gemini—featuring an Aurora Indigo/Cyan glassmorphic interface, automatic session resets on new uploads, live source citations, and built-in read-aloud voice playback.

🔗 Live App: https://created-by-junaidraza-swift-rag-engine-786.streamlit.app/

Key Features

Fresh File Session Isolation: Uploading and indexing new files cleanly resets previous chat messages, chunks, and vector indexes so questions stay focused on the active document set.

Multi-Format Ingestion: Supports PDF (pypdf), TXT, and Image OCR (easyocr when installed).

Hybrid Embeddings & FAISS Vector Search: Uses local embeddings (FastEmbed / HuggingFace) first for fast, quota-friendly indexing, with an automatic paced fallback to Gemini embeddings.

Source-Grounded Answers & Excerpt Inspector: Answers are generated from retrieved chunks with source filename badges and a dedicated Retrieved Excerpts tab showing match scores.

One-Click Read Aloud: Every assistant response includes Read Answer and Stop controls powered by browser speech synthesis (speechSynthesis).

Tech Stack

Frontend & UI: Streamlit (custom Aurora glassmorphism CSS)

LLM Inference: Google GenAI SDK (google-genai)

Vector Store & Chunking: LangChain FAISS & RecursiveCharacterTextSplitter (CHUNK_SIZE=1800, CHUNK_OVERLAP=150, TOP_K=5)

Embeddings & Parsing: FastEmbed, pypdf, optional easyocr