from __future__ import annotations

from app.memory.manager import MemoryManager
from app.memory.postgres_store import PostgresStore


def test_remember_and_recall_round_trip(memory_manager: MemoryManager):
    memory_manager.remember(session_id="s1", text="The user prefers dark mode and lives in Calgary.")
    memory_manager.remember(session_id="s1", text="The user is building a RAG pipeline with hybrid search.")
    memory_manager.remember(session_id="s2", text="Completely unrelated fact about pandas eating bamboo.")

    hits = memory_manager.recall(query="dark mode preference", top_k=3)
    assert hits, "expected at least one memory hit"
    assert hits[0].session_id == "s1"
    assert "dark mode" in hits[0].text


def test_recall_can_be_scoped_to_a_session(memory_manager: MemoryManager):
    memory_manager.remember(session_id="s1", text="Session one fact about Calgary weather.")
    memory_manager.remember(session_id="s2", text="Session two fact about pandas eating bamboo.")

    hits = memory_manager.recall(query="pandas bamboo", top_k=5, session_id="s2")
    assert all(h.session_id == "s2" for h in hits)
    assert any("bamboo" in h.text for h in hits)


def test_remember_also_writes_a_durable_postgres_row(memory_manager: MemoryManager, postgres_store: PostgresStore):
    memory_manager.remember(session_id="s1", text="A fact that must survive a Chroma rebuild.")
    with postgres_store._cursor() as cur:
        cur.execute("SELECT text FROM memory_facts WHERE session_id = %s", ("s1",))
        rows = cur.fetchall()
    assert any("must survive a Chroma rebuild" in r["text"] for r in rows)


def test_handoff_lifecycle(postgres_store: PostgresStore):
    postgres_store.ensure_session("s1")
    handoff_id = postgres_store.create_handoff("s1", "Can I refund this?", "order #42")
    pending = postgres_store.list_pending_handoffs()
    assert any(h.id == handoff_id and h.status == "pending" for h in pending)

    postgres_store.resolve_handoff("s1", "Yes, approved")
    pending_after = postgres_store.list_pending_handoffs()
    assert not any(h.id == handoff_id for h in pending_after)


def test_session_status_transitions(postgres_store: PostgresStore):
    postgres_store.ensure_session("s1")
    assert postgres_store.get_session_status("s1") == "running"
    postgres_store.set_session_status("s1", "waiting_for_human")
    assert postgres_store.get_session_status("s1") == "waiting_for_human"
    postgres_store.set_session_status("s1", "done")
    assert postgres_store.get_session_status("s1") == "done"


def test_message_transcript_ordering(postgres_store: PostgresStore):
    postgres_store.ensure_session("s1")
    postgres_store.log_message("s1", "user", "hello")
    postgres_store.log_message("s1", "assistant", "hi there")
    messages = postgres_store.list_messages("s1")
    assert [m["role"] for m in messages] == ["user", "assistant"]
