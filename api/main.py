"""FastAPI layer: thin REST surface over the Celery task queue + Postgres.

Deliberately does not build the chat model, Chroma client or compiled
graph -- those are only needed where the agent actually reasons (the
Celery worker). The API process only needs Postgres (sessions, transcript,
handoffs) and a Celery client to enqueue tasks, so it stays fast to start
and easy to scale independently of the worker.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from celery.result import AsyncResult
from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.memory.postgres_store import PostgresStore
from api.schemas import (
    CreateSessionResponse,
    HandoffOut,
    MessageOut,
    RespondToHandoffRequest,
    SendMessageRequest,
    SessionSummary,
    TaskEnqueuedResponse,
    TaskStatusResponse,
)
from worker.celery_app import celery_app
from worker.tasks import resume_agent_turn, run_agent_turn

import uuid


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    store = PostgresStore(settings.postgres_dsn)
    store.setup_schema()
    app.state.store = store
    yield
    store.close()


app = FastAPI(title="Multi-Agent Workflow API", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.post("/sessions", response_model=CreateSessionResponse)
def create_session() -> CreateSessionResponse:
    session_id = str(uuid.uuid4())
    app.state.store.ensure_session(session_id)
    return CreateSessionResponse(session_id=session_id)


@app.get("/sessions", response_model=list[SessionSummary])
def list_sessions() -> list[SessionSummary]:
    return [SessionSummary(**row) for row in app.state.store.list_sessions()]


@app.get("/sessions/{session_id}/history", response_model=list[MessageOut])
def session_history(session_id: str) -> list[MessageOut]:
    return [MessageOut(**row) for row in app.state.store.list_messages(session_id)]


@app.post("/sessions/{session_id}/messages", response_model=TaskEnqueuedResponse)
def send_message(session_id: str, body: SendMessageRequest) -> TaskEnqueuedResponse:
    app.state.store.ensure_session(session_id)
    async_result = run_agent_turn.delay(session_id, body.message)
    return TaskEnqueuedResponse(task_id=async_result.id)


@app.get("/tasks/{task_id}", response_model=TaskStatusResponse)
def task_status(task_id: str) -> TaskStatusResponse:
    result = AsyncResult(task_id, app=celery_app)
    payload = None
    if result.successful():
        payload = result.result
    elif result.failed():
        payload = {"error": str(result.result)}
    return TaskStatusResponse(task_id=task_id, state=result.state, result=payload)


@app.get("/handoffs", response_model=list[HandoffOut])
def list_handoffs() -> list[HandoffOut]:
    records = app.state.store.list_pending_handoffs()
    return [HandoffOut(**r.__dict__) for r in records]


@app.post("/handoffs/{session_id}/respond", response_model=TaskEnqueuedResponse)
def respond_to_handoff(session_id: str, body: RespondToHandoffRequest) -> TaskEnqueuedResponse:
    status = app.state.store.get_session_status(session_id)
    if status != "waiting_for_human":
        raise HTTPException(
            status_code=409,
            detail=f"Session {session_id} is not waiting for human input (status={status}).",
        )
    async_result = resume_agent_turn.delay(session_id, body.response)
    return TaskEnqueuedResponse(task_id=async_result.id)
