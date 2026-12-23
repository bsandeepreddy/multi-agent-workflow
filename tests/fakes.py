"""Test doubles.

`FakeEmbeddingProvider` exists because this sandbox's egress proxy blocks
huggingface.co (confirmed live -- sentence-transformers can't download
`all-MiniLM-L6-v2` here), and no OpenAI API key is available either. It is
a deterministic bag-of-words hashing embedding: good enough to prove the
memory-manager/Chroma plumbing round-trips correctly (same text embeds to
the same vector, similar/overlapping text scores higher), not meant to
capture real semantic similarity. Production code (app/memory/embeddings.py)
is untouched by this -- see the README for how a real deployment avoids
this exact network restriction (pre-baking the model into the Docker image,
the same fix already used for tiktoken/NLTK in the companion RAG project).

`FakeToolChatModel` is a `GenericFakeChatModel` with a no-op `bind_tools`
(the base fake doesn't implement one) so the planner node's
`chat_model.bind_tools(tools)` call works without hitting a real provider.
It plays back a fixed sequence of AIMessages, which is enough to exercise
every real branch of the graph (plain tool call, request_human_review,
final answer) deterministically.
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from app.memory.embeddings import EmbeddingProvider

_FAKE_EMBED_DIM = 64


class FakeEmbeddingProvider(EmbeddingProvider):
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def dim(self) -> int:
        return _FAKE_EMBED_DIM

    @staticmethod
    def _embed_one(text: str) -> list[float]:
        vec = [0.0] * _FAKE_EMBED_DIM
        for word in text.lower().split():
            h = int(hashlib.sha256(word.encode()).hexdigest(), 16)
            vec[h % _FAKE_EMBED_DIM] += 1.0
        norm = sum(v * v for v in vec) ** 0.5
        if norm > 0:
            vec = [v / norm for v in vec]
        return vec


class FakeToolChatModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":  # noqa: ANN401
        return self


def scripted_model(messages: Iterator) -> FakeToolChatModel:
    return FakeToolChatModel(messages=messages)
