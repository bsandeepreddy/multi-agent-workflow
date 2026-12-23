"""MemoryManager: the single entry point the rest of the app uses for
"remember this" / "recall something relevant".

Writes go to both stores: Postgres gets a durable, literal row (so a human
can audit exactly what the agent chose to remember and when); Chroma gets
the embedding for similarity search. Chroma is treated as a derived index,
not a source of truth -- if it were lost/rebuilt, `memory_facts` in
Postgres has everything needed to re-embed and repopulate it (not
implemented here, but the data model supports it; noted in the README).
"""
from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings
from app.memory.embeddings import EmbeddingProvider, build_embedding_provider
from app.memory.postgres_store import PostgresStore
from app.memory.vector_memory import MemoryHit, VectorMemory, build_chroma_client


@dataclass
class MemoryManager:
    postgres: PostgresStore
    vector: VectorMemory
    embeddings: EmbeddingProvider

    def remember(self, *, session_id: str | None, text: str, metadata: dict | None = None) -> None:
        if not text or not text.strip():
            return
        self.postgres.record_memory_fact(session_id, text, metadata)
        [embedding] = self.embeddings.embed([text])
        self.vector.add(text=text, embedding=embedding, session_id=session_id, metadata=metadata)

    def recall(self, *, query: str, top_k: int = 4, session_id: str | None = None) -> list[MemoryHit]:
        [embedding] = self.embeddings.embed([query])
        # Recall is intentionally global by default (session_id=None): the
        # point of long-term memory is surfacing relevant context from
        # *other* sessions too, not just replaying the current thread
        # (which is already in the message history).
        return self.vector.query(embedding=embedding, top_k=top_k, session_id=session_id)


def build_memory_manager(settings: Settings) -> MemoryManager:
    postgres = PostgresStore(settings.postgres_dsn)
    postgres.setup_schema()
    chroma_client = build_chroma_client(settings)
    vector = VectorMemory(chroma_client, settings.chroma_collection)
    embeddings = build_embedding_provider(settings)
    return MemoryManager(postgres=postgres, vector=vector, embeddings=embeddings)
