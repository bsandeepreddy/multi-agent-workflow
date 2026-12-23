"""Not a pytest file -- a throwaway script used once during development to
start a REAL celery worker process (consuming from the real local Redis
broker) with the chat model swapped for a scripted fake, so the actual
Celery+Redis task dispatch/execution path could be verified end-to-end
without needing a live LLM API key. See README for what this proved.
"""
import itertools

from langchain_core.messages import AIMessage

import worker.tasks as tasks_module
from app.memory.manager import MemoryManager
from app.memory.postgres_store import PostgresStore
from app.memory.vector_memory import VectorMemory, build_chroma_client
from tests.fakes import FakeEmbeddingProvider

_RESPONSES = itertools.cycle(
    [
        AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}]),
        AIMessage(content="6 times 7 is 42."),
        AIMessage(
            content="",
            tool_calls=[{
                "name": "request_human_review",
                "args": {"question": "Should I proceed with this refund?", "context": "live worker test"},
                "id": "hr1",
            }],
        ),
        AIMessage(content="Done -- refund processed per human approval."),
    ]
)


def _fake_build_chat_model(_settings):
    from tests.fakes import FakeToolChatModel

    return FakeToolChatModel(messages=_RESPONSES)


def _fake_build_memory_manager(settings):
    postgres = PostgresStore(settings.postgres_dsn)
    postgres.setup_schema()
    chroma_client = build_chroma_client(settings)
    vector = VectorMemory(chroma_client, settings.chroma_collection)
    return MemoryManager(postgres=postgres, vector=vector, embeddings=FakeEmbeddingProvider())


tasks_module.build_chat_model = _fake_build_chat_model
tasks_module.build_memory_manager = _fake_build_memory_manager
tasks_module._get_runtime.cache_clear()

from worker.celery_app import celery_app  # noqa: E402

if __name__ == "__main__":
    celery_app.worker_main(["worker", "--loglevel=info", "--concurrency=1", "-P", "solo"])
