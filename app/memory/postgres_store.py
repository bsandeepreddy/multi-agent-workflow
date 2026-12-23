"""Structured memory: sessions, messages, tickets and human-handoff records.

This is the durable "system of record" side of memory. The semantic /
similarity-search side lives in `vector_memory.py` (Chroma). The two are
deliberately kept separate: Postgres answers "what exactly happened, in
order, and what is still pending" (listing pending handoffs, replaying a
session's transcript); Chroma answers "what's relevant to this new query"
(fuzzy recall across sessions). `MemoryManager.remember()` writes to both
so neither is the single point of failure for "what does the agent know".

Schema creation is lazy (CREATE TABLE IF NOT EXISTS on first use), matching
this project's companion RAG pipeline's pgvector store. For a real
deployment this would want a proper migration tool (Alembic); noted in the
README.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Literal

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'running',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS messages (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    extra JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS memory_facts (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT,
    text TEXT NOT NULL,
    metadata JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS tickets (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL DEFAULT 'normal',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS handoffs (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    question TEXT NOT NULL,
    context TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    response TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_handoffs_status ON handoffs(status);
"""


@dataclass
class HandoffRecord:
    id: int
    session_id: str
    question: str
    context: str | None
    status: str
    response: str | None
    created_at: datetime
    resolved_at: datetime | None


SessionStatus = Literal["running", "waiting_for_human", "done", "error"]


class PostgresStore:
    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_size,
            max_size=max_size,
            kwargs={"autocommit": True, "row_factory": dict_row},
            open=False,
        )
        self._pool.open()

    def close(self) -> None:
        self._pool.close()

    @contextmanager
    def _cursor(self) -> Iterator[psycopg.Cursor]:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                yield cur

    def setup_schema(self) -> None:
        with self._cursor() as cur:
            cur.execute(_SCHEMA_SQL)

    # --- sessions ---

    def ensure_session(self, session_id: str) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO sessions (id) VALUES (%s) ON CONFLICT (id) DO NOTHING",
                (session_id,),
            )

    def set_session_status(self, session_id: str, status: SessionStatus) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE sessions SET status = %s, updated_at = now() WHERE id = %s",
                (status, session_id),
            )

    def get_session_status(self, session_id: str) -> str | None:
        with self._cursor() as cur:
            cur.execute("SELECT status FROM sessions WHERE id = %s", (session_id,))
            row = cur.fetchone()
            return row["status"] if row else None

    def list_sessions(self, limit: int = 50) -> list[dict]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT id, status, created_at, updated_at FROM sessions "
                "ORDER BY updated_at DESC LIMIT %s",
                (limit,),
            )
            return cur.fetchall()

    # --- messages ---

    def log_message(self, session_id: str, role: str, content: str, extra: dict | None = None) -> None:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO messages (session_id, role, content, extra) VALUES (%s, %s, %s, %s)",
                (session_id, role, content, json.dumps(extra) if extra else None),
            )

    def list_messages(self, session_id: str) -> list[dict]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT role, content, extra, created_at FROM messages "
                "WHERE session_id = %s ORDER BY id ASC",
                (session_id,),
            )
            return cur.fetchall()

    # --- memory facts (structured mirror of what's embedded in Chroma) ---

    def record_memory_fact(self, session_id: str | None, text: str, metadata: dict | None = None) -> int:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO memory_facts (session_id, text, metadata) VALUES (%s, %s, %s) RETURNING id",
                (session_id, text, json.dumps(metadata) if metadata else None),
            )
            return cur.fetchone()["id"]

    # --- tickets ---

    def create_ticket(self, title: str, description: str, priority: str = "normal") -> int:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO tickets (title, description, priority) VALUES (%s, %s, %s) RETURNING id",
                (title, description, priority),
            )
            return cur.fetchone()["id"]

    # --- handoffs ---

    def create_handoff(self, session_id: str, question: str, context: str | None) -> int:
        with self._cursor() as cur:
            cur.execute(
                "INSERT INTO handoffs (session_id, question, context) VALUES (%s, %s, %s) RETURNING id",
                (session_id, question, context),
            )
            return cur.fetchone()["id"]

    def list_pending_handoffs(self) -> list[HandoffRecord]:
        with self._cursor() as cur:
            cur.execute(
                "SELECT * FROM handoffs WHERE status = 'pending' ORDER BY created_at ASC"
            )
            return [HandoffRecord(**row) for row in cur.fetchall()]

    def resolve_handoff(self, session_id: str, response: str) -> None:
        with self._cursor() as cur:
            cur.execute(
                "UPDATE handoffs SET status = 'resolved', response = %s, resolved_at = %s "
                "WHERE session_id = %s AND status = 'pending'",
                (response, datetime.now(timezone.utc), session_id),
            )
