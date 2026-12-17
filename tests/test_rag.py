import uuid
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import delete

from app.core.db import AsyncSessionLocal
from app.main import app
from app.models.knowledge import Document


@pytest.fixture(autouse=True)
async def clean_db():
    async with AsyncSessionLocal() as session:
        await session.execute(delete(Document))
        await session.commit()
    yield


@pytest.mark.asyncio
async def test_ingest_versioning_and_grounded_qa():
    slug = f"policy-{uuid.uuid4().hex[:8]}"
    doc_text = (
        "# Remote Work Policy\n"
        "Engineers may work remotely up to three days per week with team lead approval.\n\n"
        "## Core Hours\n"
        "All team members must be available during core overlap hours from 10:00 to 14:00 WAT."
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Initial ingest -> v1
        r1 = await client.post(
            "/v1/documents",
            json={
                "external_id": slug,
                "title": "Remote Work Policy",
                "category": "hr",
                "content": doc_text,
            },
        )
        assert r1.status_code == 201
        d1 = r1.json()
        assert d1["version"] == 1
        assert d1["unchanged_skip"] is False

        # 2. Re-ingest identical content -> skipped, still v1
        r2 = await client.post(
            "/v1/documents",
            json={
                "external_id": slug,
                "title": "Remote Work Policy",
                "category": "hr",
                "content": doc_text,
            },
        )
        assert r2.status_code == 201
        d2 = r2.json()
        assert d2["version"] == 1
        assert d2["unchanged_skip"] is True

        # 3. Update content -> v2
        updated_text = doc_text.replace("three days", "four days")
        r3 = await client.post(
            "/v1/documents",
            json={
                "external_id": slug,
                "title": "Remote Work Policy",
                "category": "hr",
                "content": updated_text,
            },
        )
        assert r3.status_code == 201
        assert r3.json()["version"] == 2
        assert r3.json()["unchanged_skip"] is False

        # 4. Ask grounded question with category filter
        qa = await client.post(
            "/v1/ask",
            json={
                "question": "How many days per week can engineers work remotely?",
                "category": "hr",
                "min_similarity": 0.05,
            },
        )
        assert qa.status_code == 200
        qa_data = qa.json()
        assert qa_data["refused"] is False
        assert "four days" in qa_data["answer"]
        assert len(qa_data["citations"]) >= 1
        assert qa_data["citations"][0]["document_version"] == 2

        # 5. High similarity threshold forces refusal when nothing matches
        refusal = await client.post(
            "/v1/ask",
            json={
                "question": "Quantum propulsion fuel mixture specifications",
                "category": "hr",
                "min_similarity": 0.99,
            },
        )
        assert refusal.status_code == 200
        assert refusal.json()["refused"] is True
        assert refusal.json()["citations"] == []