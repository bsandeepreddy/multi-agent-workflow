"""Shared pytest fixtures.

These tests run against REAL local services rather than mocks for
Postgres/Chroma/Redis -- all three are genuinely available in the dev
sandbox (Postgres 16 and Redis are preinstalled; Chroma is started as a
local server). Only the LLM is faked (`tests/fakes.py`), because no model
API key or network egress to a provider is available here; everything
else -- schema creation, the checkpointer, the real ToolNode executing
real tools, real memory read/write, and (in test_api.py) a real separate
Celery worker process consuming from real Redis -- runs for real.
"""
from __future__ import annotations

import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from app.checkpointer import get_checkpointer
from app.config import Settings
from app.memory.manager import MemoryManager
from app.memory.postgres_store import PostgresStore
from app.memory.vector_memory import VectorMemory, build_chroma_client
from tests.fakes import FakeEmbeddingProvider

TEST_POSTGRES_DSN = "postgresql://agent:agent@localhost:5432/agent_workflow_test"
TEST_CHROMA_HOST = "localhost"
TEST_CHROMA_PORT = 8200
TEST_REDIS_URL = "redis://localhost:6379/0"
TEST_REDIS_RESULT_URL = "redis://localhost:6379/1"


@pytest.fixture
def settings() -> Settings:
    return Settings(
        postgres_dsn=TEST_POSTGRES_DSN,
        chroma_mode="http",
        chroma_host=TEST_CHROMA_HOST,
        chroma_port=TEST_CHROMA_PORT,
        chroma_collection=f"test_{uuid.uuid4().hex[:8]}",
        redis_url=TEST_REDIS_URL,
        celery_broker_url=TEST_REDIS_URL,
        celery_result_backend=TEST_REDIS_RESULT_URL,
        max_planner_steps=4,
        memory_recall_top_k=4,
    )


@pytest.fixture
def postgres_store(settings: Settings):
    store = PostgresStore(settings.postgres_dsn)
    store.setup_schema()
    yield store
    with store._cursor() as cur:  # test-only direct cleanup between tests
        cur.execute("TRUNCATE handoffs, messages, memory_facts, tickets, sessions RESTART IDENTITY CASCADE")
    store.close()


@pytest.fixture
def memory_manager(settings: Settings, postgres_store: PostgresStore) -> MemoryManager:
    client = build_chroma_client(settings)
    vector = VectorMemory(client, settings.chroma_collection)
    return MemoryManager(postgres=postgres_store, vector=vector, embeddings=FakeEmbeddingProvider())


@pytest.fixture
def checkpointer(settings: Settings):
    return get_checkpointer(settings.postgres_dsn)


# --- live worker subprocess, for the API tests ---

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def live_celery_worker():
    """Start the real celery worker (tests/live_worker_entrypoint.py) as a
    subprocess against the real local Redis broker, with a scripted fake
    chat model. Session-scoped: one worker process serves every test in
    test_api.py / test_celery_tasks.py's live-queue tests.
    """
    env = {
        "PATH": "/usr/bin:/bin:" + str(Path(sys.executable).parent),
        "PYTHONPATH": str(PROJECT_ROOT),
        "POSTGRES_DSN": TEST_POSTGRES_DSN,
        "CHROMA_MODE": "http",
        "CHROMA_HOST": TEST_CHROMA_HOST,
        "CHROMA_PORT": str(TEST_CHROMA_PORT),
        "CHROMA_COLLECTION": f"test_live_worker_{uuid.uuid4().hex[:8]}",
        "REDIS_URL": TEST_REDIS_URL,
        "CELERY_BROKER_URL": TEST_REDIS_URL,
        "CELERY_RESULT_BACKEND": TEST_REDIS_RESULT_URL,
        "LLM_BACKEND": "openai",
        "OPENAI_API_KEY": "sk-test-unused-fake-model-is-used-instead",
    }
    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "tests" / "live_worker_entrypoint.py")],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    # Wait for the "ready" line rather than a fixed sleep.
    deadline = time.monotonic() + 20
    ready = False
    output_lines: list[str] = []
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            time.sleep(0.1)
            continue
        output_lines.append(line)
        if "ready" in line.lower():
            ready = True
            break
    if not ready:
        proc.terminate()
        raise RuntimeError("live celery worker did not become ready:\n" + "".join(output_lines))
    yield proc
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
