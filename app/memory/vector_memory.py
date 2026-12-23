"""Chroma-backed semantic memory store.

Embeddings are supplied explicitly by the caller (via an EmbeddingProvider)
rather than relying on Chroma's built-in default embedding function, so the
same embedding backend is used consistently for both writes and queries
regardless of which Chroma client mode is in play.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import chromadb

from app.config import Settings


@dataclass
class MemoryHit:
    session_id: str | None
    text: str
    score: float  # higher = more relevant (converted from Chroma's distance)


def build_chroma_client(settings: Settings) -> chromadb.ClientAPI:
    if settings.chroma_mode == "http":
        return chromadb.HttpClient(host=settings.chroma_host, port=settings.chroma_port)
    elif settings.chroma_mode == "persistent":
        return chromadb.PersistentClient(path=settings.chroma_persist_dir)
    elif settings.chroma_mode == "ephemeral":
        return chromadb.EphemeralClient()
    else:
        raise ValueError(f"Unknown chroma_mode: {settings.chroma_mode}")


class VectorMemory:
    def __init__(self, client: chromadb.ClientAPI, collection_name: str) -> None:
        # embedding_function=None: we always pass our own embeddings explicitly,
        # both on add() and on query().
        self._collection = client.get_or_create_collection(
            name=collection_name, embedding_function=None
        )

    def add(self, *, text: str, embedding: list[float], session_id: str | None, metadata: dict | None = None) -> str:
        doc_id = str(uuid.uuid4())
        meta = {"session_id": session_id or ""}
        if metadata:
            meta.update(metadata)
        self._collection.add(
            ids=[doc_id], embeddings=[embedding], documents=[text], metadatas=[meta]
        )
        return doc_id

    def query(
        self,
        *,
        embedding: list[float],
        top_k: int,
        session_id: str | None = None,
    ) -> list[MemoryHit]:
        where = {"session_id": session_id} if session_id else None
        result = self._collection.query(
            query_embeddings=[embedding], n_results=top_k, where=where
        )
        hits: list[MemoryHit] = []
        ids = result.get("ids") or [[]]
        documents = result.get("documents") or [[]]
        metadatas = result.get("metadatas") or [[]]
        distances = result.get("distances") or [[]]
        if not ids or not ids[0]:
            return hits
        for doc, meta, dist in zip(documents[0], metadatas[0], distances[0]):
            # Chroma returns a distance (lower = closer); convert to a
            # "higher is better" score so callers don't have to remember
            # which direction is good.
            score = 1.0 / (1.0 + dist)
            hits.append(MemoryHit(session_id=(meta or {}).get("session_id") or None, text=doc, score=score))
        return hits

    def count(self) -> int:
        return self._collection.count()
