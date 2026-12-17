# Orbit Assistant

A document retrieval-augmented generation (RAG) and grounded Q&A service built with **FastAPI**, **SQLAlchemy (async)**, **Alembic**, **PostgreSQL**, and **`pgvector`**, designed around versioned ingestion, heading-aware chunking, metadata-filtered vector retrieval, explicit citations, and refusal handling.

## Key Engineering Decisions

* **Idempotent Ingestion & Atomic Versioning**: Documents are keyed by `external_id` and hashed with SHA-256 (`content_hash`). Re-ingesting unchanged content skips redundant work (`unchanged_skip: true`), while updated content increments `version` and atomically replaces old chunks inside a single transaction.
* **Heading-Aware Chunking with Character Offsets**: Documents are split along Markdown headings first (`#`–`######`) and then windowed with configurable overlap while tracking `section_title`, `char_start`, and `char_end` for verifiable source citations.
* **Metadata-Filtered Vector Search (`pgvector`)**: Queries embed via the configured embedding provider and rank `DocumentChunk` rows using `cosine_distance`, with optional `category` filtering and a `min_similarity` cutoff.
* **Grounded Answers, Citations & Refusals**: Answers are synthesized from retrieved chunks with inline `[Source N]` markers and structured citation objects (`document_id`, `document_version`, `chunk_id`, `section_title`, character spans, and similarity score), returning `refused: true` with an empty citation list when evidence is missing or below threshold.
* **Local & OpenAI-Compatible Provider Modes**: Supports offline deterministic hash embeddings + extractive synthesis (`PROVIDER_MODE="local"`) for zero-cost local development and testing, or OpenAI-compatible `/embeddings` and `/chat/completions` endpoints (`PROVIDER_MODE="openai_compatible"`).

## Project Structure

```text
orbit-assistant/
├── alembic/
├── app/
│   ├── api/
│   │   └── routes/
│   │       └── knowledge.py
│   ├── core/
│   │   ├── config.py
│   │   └── db.py
│   ├── models/
│   │   └── knowledge.py
│   ├── schemas/
│   │   └── knowledge.py
│   ├── services/
│   │   ├── chunker.py
│   │   ├── providers.py
│   │   └── rag_service.py
│   └── main.py
├── tests/
│   ├── conftest.py
│   └── test_rag.py
├── pyproject.toml
└── README.md