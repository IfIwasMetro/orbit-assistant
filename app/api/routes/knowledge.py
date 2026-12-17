import uuid
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.schemas.knowledge import (
    AskRequest,
    AskResponse,
    DocumentIngestRequest,
    DocumentResponse,
)
from app.services.providers import get_providers
from app.services.rag_service import (
    answer_question,
    delete_document,
    ingest_document,
    list_documents,
)

router = APIRouter(prefix="/v1", tags=["knowledge"])


@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def create_or_version_document(
    payload: DocumentIngestRequest,
    db: AsyncSession = Depends(get_db),
):
    embedder, _ = get_providers()
    doc, unchanged = await ingest_document(
        db=db,
        embedder=embedder,
        external_id=payload.external_id,
        title=payload.title,
        content=payload.content,
        category=payload.category,
        metadata_json=payload.metadata_json,
    )
    resp = DocumentResponse.model_validate(doc)
    resp.unchanged_skip = unchanged
    return resp


@router.get("/documents", response_model=list[DocumentResponse])
async def get_documents(
    category: str | None = Query(default=None),
    db: AsyncSession = Depends(get_db),
):
    return await list_documents(db=db, category=category)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_document(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    deleted = await delete_document(db=db, document_id=document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")


@router.post("/ask", response_model=AskResponse)
async def ask_knowledge_base(
    payload: AskRequest,
    db: AsyncSession = Depends(get_db),
):
    embedder, answerer = get_providers()
    return await answer_question(
        db=db,
        embedder=embedder,
        answerer=answerer,
        question=payload.question,
        category=payload.category,
        top_k=payload.top_k,
        min_similarity=payload.min_similarity,
    )