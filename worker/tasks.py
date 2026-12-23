"""Celery tasks that drive one "turn" of the agent graph.

Each task builds (once per worker process, via `_get_runtime`) the compiled
LangGraph app and the shared MemoryManager, then either starts a new turn
(`run_agent_turn`) or resumes one that paused on a human handoff
(`resume_agent_turn`). Both funnel through `_process_invoke_result`, which
is where an `interrupt()` is told apart from a normal finished turn: if
LangGraph's result carries a `__interrupt__` key, we record a pending
handoff row and flip the session to `waiting_for_human`; otherwise we log
the final answer and mark the session `done`.
"""
from __future__ import annotations

import functools

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from app.checkpointer import build_checkpointer
from app.config import get_settings
from app.graph import build_graph
from app.llm import build_chat_model
from app.memory.manager import MemoryManager, build_memory_manager
from worker.celery_app import celery_app


@functools.lru_cache
def _get_runtime():
    """Build the compiled graph + memory manager once per worker process."""
    settings = get_settings()
    chat_model = build_chat_model(settings)
    memory_manager = build_memory_manager(settings)
    checkpointer = build_checkpointer(settings)
    graph = build_graph(settings, chat_model, memory_manager, checkpointer)
    return graph, memory_manager


def _thread_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def _final_answer(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls:
            return m.content if isinstance(m.content, str) else str(m.content)
    return ""


def _process_invoke_result(session_id: str, memory_manager: MemoryManager, result: dict) -> dict:
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value or {}
        memory_manager.postgres.create_handoff(
            session_id=session_id,
            question=payload.get("question", ""),
            context=payload.get("context"),
        )
        memory_manager.postgres.set_session_status(session_id, "waiting_for_human")
        return {
            "status": "waiting_for_human",
            "question": payload.get("question", ""),
            "context": payload.get("context", ""),
        }

    answer = _final_answer(result.get("messages", []))
    memory_manager.postgres.set_session_status(session_id, "done")
    memory_manager.postgres.log_message(session_id, "assistant", answer)
    return {"status": "done", "answer": answer}


@celery_app.task(name="worker.tasks.run_agent_turn", bind=True, max_retries=2, default_retry_delay=5)
def run_agent_turn(self, session_id: str, user_message: str) -> dict:
    graph, memory_manager = _get_runtime()
    memory_manager.postgres.ensure_session(session_id)
    memory_manager.postgres.log_message(session_id, "user", user_message)
    memory_manager.postgres.set_session_status(session_id, "running")

    try:
        result = graph.invoke(
            {"messages": [HumanMessage(content=user_message)], "session_id": session_id, "steps": 0},
            config=_thread_config(session_id),
        )
    except Exception as exc:  # noqa: BLE001
        memory_manager.postgres.set_session_status(session_id, "error")
        raise self.retry(exc=exc)

    return _process_invoke_result(session_id, memory_manager, result)


@celery_app.task(name="worker.tasks.resume_agent_turn", bind=True, max_retries=2, default_retry_delay=5)
def resume_agent_turn(self, session_id: str, human_response: str) -> dict:
    graph, memory_manager = _get_runtime()
    memory_manager.postgres.log_message(session_id, "human_reviewer", human_response)
    memory_manager.postgres.resolve_handoff(session_id, human_response)
    memory_manager.postgres.set_session_status(session_id, "running")

    try:
        result = graph.invoke(Command(resume=human_response), config=_thread_config(session_id))
    except Exception as exc:  # noqa: BLE001
        memory_manager.postgres.set_session_status(session_id, "error")
        raise self.retry(exc=exc)

    return _process_invoke_result(session_id, memory_manager, result)
