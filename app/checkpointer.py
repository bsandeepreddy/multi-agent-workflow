"""LangGraph checkpointer backed by Postgres.

This is what makes "hand off to a human when unsure" durable rather than
an in-memory trick: when a tool calls `interrupt()`, LangGraph persists the
full graph state (message history, step count, pending task) to this
checkpointer. A Celery worker can pick up the resume on a different
process -- or after a restart -- days later, as long as it has the same
thread_id and connection string.

We build our own pooled connection and pass it to `PostgresSaver` rather
than using `PostgresSaver.from_conn_string(...)` as a context manager,
because the latter is meant to be opened and closed around a single
`with` block; a Celery worker process wants one pool opened once and
reused across many task invocations. `PostgresSaver.from_conn_string`
internally opens connections with `autocommit=True, prepare_threshold=0,
row_factory=dict_row` -- we mirror that exactly via the pool's `kwargs`.
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import Settings


@lru_cache
def get_checkpointer(dsn: str) -> PostgresSaver:
    pool = ConnectionPool(
        conninfo=dsn,
        min_size=1,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=False,
    )
    pool.open()
    saver = PostgresSaver(pool)
    saver.setup()  # idempotent: creates checkpoint tables if they don't exist
    return saver


def build_checkpointer(settings: Settings) -> PostgresSaver:
    return get_checkpointer(settings.postgres_dsn)
