from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class CreateSessionResponse(BaseModel):
    session_id: str


class SendMessageRequest(BaseModel):
    message: str


class TaskEnqueuedResponse(BaseModel):
    task_id: str


class TaskStatusResponse(BaseModel):
    task_id: str
    state: str  # PENDING | STARTED | RETRY | SUCCESS | FAILURE
    result: dict | None = None


class SessionSummary(BaseModel):
    id: str
    status: str
    created_at: datetime
    updated_at: datetime


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: datetime


class HandoffOut(BaseModel):
    id: int
    session_id: str
    question: str
    context: str | None
    status: str
    response: str | None
    created_at: datetime
    resolved_at: datetime | None


class RespondToHandoffRequest(BaseModel):
    response: str
