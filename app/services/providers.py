import hashlib
import math
import re
from dataclasses import dataclass
import httpx

from app.core.config import settings

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class SynthesisResult:
    answer: str
    refused: bool
    refusal_reason: str | None = None


class EmbeddingProvider:
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError


class AnswerProvider:
    async def synthesize(
        self,
        question: str,
        chunks: list[dict],
    ) -> SynthesisResult:
        raise NotImplementedError


class LocalHashEmbeddingProvider(EmbeddingProvider):
    """Deterministic offline embedding generator normalized to unit length."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            idx = int.from_bytes(digest[:8], "little") % self.dim
            sign = 1.0 if (digest[8] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(x * x for x in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [x / norm for x in vec]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]


class LocalExtractiveAnswerProvider(AnswerProvider):
    """Grounded extractive synthesizer that refuses when evidence is insufficient."""

    async def synthesize(self, question: str, chunks: list[dict]) -> SynthesisResult:
        if not chunks:
            return SynthesisResult(
                answer="I do not have enough information in the ingested documents to answer that question.",
                refused=True,
                refusal_reason="No matching document chunks met the relevance threshold.",
            )

        q_terms = set(TOKEN_RE.findall(question.lower())) - {
            "the", "a", "an", "is", "are", "was", "were", "what", "who",
            "when", "where", "why", "how", "do", "does", "did", "to", "of",
            "in", "on", "for", "and", "or",
        }

        scored_sentences: list[tuple[int, int, str, int]] = []
        for rank, ch in enumerate(chunks, start=1):
            sentences = re.split(r"(?<=[.!?])\s+|\n+", ch["content"])
            for sent in sentences:
                s = sent.strip()
                if len(s) < 12:
                    continue
                s_terms = set(TOKEN_RE.findall(s.lower()))
                overlap = len(q_terms & s_terms)
                scored_sentences.append((overlap, -rank, s, rank))

        scored_sentences.sort(reverse=True)
        selected = [item for item in scored_sentences if item[0] > 0][:3]

        if not selected:
            # Fall back to the top retrieved chunk's first clear lines if query terms didn't literal-match
            top = chunks[0]
            snippet = top["content"].strip().splitlines()[0][:240]
            return SynthesisResult(
                answer=f"{snippet} [Source {1}]",
                refused=False,
            )

        parts = [f"{sent} [Source {rank}]" for _, _, sent, rank in selected]
        return SynthesisResult(answer=" ".join(parts), refused=False)


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
        payload = {"model": settings.embedding_model, "input": texts}
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/embeddings",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda item: item["index"])
            return [item["embedding"] for item in data]


class OpenAICompatibleAnswerProvider(AnswerProvider):
    async def synthesize(self, question: str, chunks: list[dict]) -> SynthesisResult:
        if not chunks:
            return SynthesisResult(
                answer="I do not have enough information in the ingested documents to answer that question.",
                refused=True,
                refusal_reason="No matching document chunks met the relevance threshold.",
            )

        context_blocks = []
        for idx, ch in enumerate(chunks, start=1):
            context_blocks.append(
                f"[Source {idx}] Document: {ch['document_title']} ({ch['external_id']}), "
                f"Section: {ch['section_title'] or 'General'}\n{ch['content']}"
            )

        system_prompt = (
            "You are Orbit Assistant. Answer ONLY using the provided sources. "
            "Cite sources inline like [Source 1]. If the sources do not contain enough "
            "information to answer accurately, start your response with 'REFUSAL:' and explain why."
        )
        user_prompt = (
            f"Sources:\n\n" + "\n\n---\n\n".join(context_blocks) + f"\n\nQuestion: {question}"
        )

        headers = {"Authorization": f"Bearer {settings.llm_api_key}"}
        payload = {
            "model": settings.llm_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()

        if content.upper().startswith("REFUSAL:"):
            reason = content.split(":", 1)[1].strip()
            return SynthesisResult(
                answer=reason or "Insufficient evidence in retrieved documents.",
                refused=True,
                refusal_reason=reason,
            )

        return SynthesisResult(answer=content, refused=False)


def get_providers() -> tuple[EmbeddingProvider, AnswerProvider]:
    if settings.provider_mode == "openai_compatible" and settings.llm_api_key:
        return OpenAICompatibleEmbeddingProvider(), OpenAICompatibleAnswerProvider()
    return LocalHashEmbeddingProvider(settings.embedding_dim), LocalExtractiveAnswerProvider()