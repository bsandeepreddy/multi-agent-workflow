"""FastAPI tests driven against a REAL celery worker subprocess consuming
from the real local Redis broker (see the `live_celery_worker` fixture in
conftest.py) -- these exercise the actual queueing path end-to-end
(API process -> Redis -> separate worker process -> Redis -> API process),
not just the in-process graph logic.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import TEST_POSTGRES_DSN


@pytest.fixture
def api_client(live_celery_worker, monkeypatch):
    monkeypatch.setenv("POSTGRES_DSN", TEST_POSTGRES_DSN)
    import app.config as config_module

    config_module.reload_settings()

    from api.main import app

    with TestClient(app) as client:
        yield client


def _wait_for_task(client: TestClient, task_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    payload = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/tasks/{task_id}")
        assert resp.status_code == 200
        payload = resp.json()
        if payload["state"] in ("SUCCESS", "FAILURE"):
            return payload
        time.sleep(0.3)
    raise AssertionError(f"task {task_id} did not finish in time: {payload}")


def test_create_session_and_send_message(api_client: TestClient):
    resp = api_client.post("/sessions")
    assert resp.status_code == 200
    session_id = resp.json()["session_id"]

    resp = api_client.post(f"/sessions/{session_id}/messages", json={"message": "what is 6 times 7?"})
    assert resp.status_code == 200
    task_id = resp.json()["task_id"]

    outcome = _wait_for_task(api_client, task_id)
    assert outcome["state"] == "SUCCESS"
    assert outcome["result"]["status"] == "done"

    history = api_client.get(f"/sessions/{session_id}/history").json()
    roles = [m["role"] for m in history]
    assert roles == ["user", "assistant"]


def test_handoff_flow_end_to_end(api_client: TestClient):
    resp = api_client.post("/sessions")
    session_id = resp.json()["session_id"]

    resp = api_client.post(f"/sessions/{session_id}/messages", json={"message": "please refund my order"})
    task_id = resp.json()["task_id"]
    outcome = _wait_for_task(api_client, task_id)
    assert outcome["result"]["status"] == "waiting_for_human"

    handoffs = api_client.get("/handoffs").json()
    assert any(h["session_id"] == session_id for h in handoffs)

    resp = api_client.post(f"/handoffs/{session_id}/respond", json={"response": "Yes, approved."})
    assert resp.status_code == 200
    resume_task_id = resp.json()["task_id"]
    outcome2 = _wait_for_task(api_client, resume_task_id)
    assert outcome2["result"]["status"] == "done"

    handoffs_after = api_client.get("/handoffs").json()
    assert not any(h["session_id"] == session_id for h in handoffs_after)


def test_respond_to_non_waiting_session_is_conflict(api_client: TestClient):
    resp = api_client.post("/sessions")
    session_id = resp.json()["session_id"]
    resp = api_client.post(f"/handoffs/{session_id}/respond", json={"response": "too early"})
    assert resp.status_code == 409
