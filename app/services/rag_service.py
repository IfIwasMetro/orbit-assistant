import hashlib
import uuid
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import Document, DocumentChunk
from app.services.chunker import chunk_document
from app.services.providers import AnswerProvider, EmbeddingProvider


def compute_sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def ingest_document(
    db: AsyncSession,
    embedder: EmbeddingProvider,
    *,
    external_id: str,
    title: str,
    content: str,
    category: str = "general",
    metadata_json: dict | None = None,
) -> tuple[Document, bool]:
    """Ingest or version a document idempotently. Returns (document, unchanged_skip)."""
    content_hash = compute_sha256(content)
    meta = metadata_json or {}

    existing = (
        await db.execute(select(Document).where(Document.external_id == external_id))
    ).scalar_one_or_none()

    if existing is not None and existing.content_hash == content_hash:
        return existing, True

    drafts = chunk_document(content)
    embeddings = await embedder.embed_texts([d.content for d in drafts]) if drafts else []

    if existing is None:
        doc = Document(
            external_id=external_id,
            title=title,
            category=category,
            content_hash=content_hash,
            version=1,
            metadata_json=meta,
        )
        db.add(doc)
        await db.flush()
    else:
        doc = existing
        doc.title = title
        doc.category = category
        doc.content_hash = content_hash
        doc.version += 1
        doc.metadata_json = meta
        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        await db.flush()

    for draft, emb in zip(drafts, embeddings):
        db.add(
            DocumentChunk(
                document_id=doc.id,
                chunk_index=draft.chunk_index,
                section_title=draft.section_title,
                char_start=draft.char_start,
                char_end=draft.char_end,
                content=draft.content,
                embedding=emb,
            )
        )

    await db.commit()
    await db.refresh(doc)
    return doc, False


async def answer_question(
    db: AsyncSession,
    embedder: EmbeddingProvider,
    answerer: AnswerProvider,
    *,
    question: str,
    category: str | None = None,
    top_k: int = 4,
    min_similarity: float = 0.25,
) -> dict:
    query_vec = (await embedder.embed_texts([question]))[0]
    distance_expr = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")

    stmt = (
        select(DocumentChunk, Document, distance_expr)
        .join(Document, DocumentChunk.document_id == Document.id)
    )
    if category:
        stmt = stmt.where(Document.category == category)

    stmt = stmt.order_by(distance_expr.asc()).limit(top_k)
    rows = (await db.execute(stmt)).all()

    filtered_chunks: list[dict] = []
    citations: list[dict] = []

    for chunk, doc, distance in rows:
        similarity = round(max(0.0, 1.0 - float(distance)), 4)
        if similarity < min_similarity:
            continue

        citation_idx = len(citations) + 1
        item = {
            "source_number": citation_idx,
            "chunk_id": str(chunk.id),
            "document_id": str(doc.id),
            "external_id": doc.external_id,
            "document_title": doc.title,
            "document_version": doc.version,
            "category": doc.category,
            "section_title": chunk.section_title,
            "char_start": chunk.char_start,
            "char_end": chunk.char_end,
            "similarity": similarity,
            "content": chunk.content,
        }
        filtered_chunks.append(item)
        citations.append(
            {
                "source_number": citation_idx,
                "document_id": doc.id,
                "external_id": doc.external_id,
                "document_title": doc.title,
                "document_version": doc.version,
                "chunk_id": chunk.id,
                "section_title": chunk.section_title,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "similarity": similarity,
                "excerpt": chunk.content[:240],
            }
        )

    synth = await answerer.synthesize(question=question, chunks=filtered_chunks)

    return {
        "question": question,
        "answer": synth.answer,
        "refused": synth.refused,
        "refusal_reason": synth.refusal_reason,
        "citations": [] if synth.refused else citations,
    }


async def list_documents(db: AsyncSession, category: str | None = None) -> list[Document]:
    stmt = select(Document).order_by(Document.updated_at.desc())
    if category:
        stmt = stmt.where(Document.category == category)
    return list((await db.execute(stmt)).scalars().all())


async def delete_document(db: AsyncSession, document_id: uuid.UUID) -> bool:
    doc = await db.get(Document, document_id)
    if doc is None:
        return False
    await db.delete(doc)
    await db.commit()
    return True