"""Synchronous embedding providers for semantic memory.

Synchronous on purpose: the whole agent-turn pipeline runs inside a Celery
task (a plain blocking function), not an asyncio event loop, so there is no
benefit to an async embeddings client here -- it would just mean spinning
up and tearing down an event loop per task for no concurrency gain.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from app.config import Settings


class EmbeddingProvider(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    def dim(self) -> int: ...


class OpenAIEmbeddingProvider(EmbeddingProvider):
    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model
        self._dim = 1536 if "small" in model else 3072

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]

    def dim(self) -> int:
        return self._dim


class LocalEmbeddingProvider(EmbeddingProvider):
    """sentence-transformers, run locally -- no API key, no network call."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]

    def dim(self) -> int:
        return self._dim


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    if settings.embedding_backend == "openai":
        if not settings.openai_api_key:
            raise ValueError("EMBEDDING_BACKEND=openai but OPENAI_API_KEY is not set")
        return OpenAIEmbeddingProvider(settings.openai_api_key, settings.openai_embedding_model)
    elif settings.embedding_backend == "local":
        return LocalEmbeddingProvider(settings.local_embedding_model)
    else:
        raise ValueError(f"Unknown embedding_backend: {settings.embedding_backend}")
