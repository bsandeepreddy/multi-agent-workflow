"""Celery application wired to Redis as both broker and result backend.

Why Celery at all, given LangGraph's checkpointer already durably persists
pauses/resumes? Three reasons, all independent of the human-handoff
mechanism:
  1. Decoupling: the API process returns instantly (a task id) instead of
     holding an HTTP connection open for a potentially multi-step agent
     loop + LLM calls.
  2. Retries/backoff for a task that fails due to a transient provider
     error, without the caller having to implement that.
  3. A natural place to run background upkeep (e.g. a periodic check for
     handoffs that have been pending too long) via Celery beat, independent
     of any particular web request.
"""
from __future__ import annotations

from celery import Celery

from app.config import get_settings

settings = get_settings()

celery_app = Celery(
    "multi_agent_workflow",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
    result_expires=3600,
    worker_prefetch_multiplier=1,
)

# Ensure tasks module is registered with this app.
celery_app.autodiscover_tasks(["worker"])
