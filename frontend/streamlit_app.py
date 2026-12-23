"""Streamlit frontend for the multi-agent workflow system.

Talks to the FastAPI backend over plain HTTP (see `api/main.py`) -- nothing
here reaches Postgres, Redis or Chroma directly. That separation is
deliberate: a React frontend could be swapped in later against the exact
same REST surface without touching the backend at all.
"""
from __future__ import annotations

import time

import os

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000")

POLL_INTERVAL_SECONDS = 1.0
POLL_TIMEOUT_SECONDS = 60.0

st.set_page_config(page_title="Multi-Agent Workflow", layout="wide")


@st.cache_resource
def _client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE_URL, timeout=10.0)


def _poll_task(task_id: str) -> dict:
    client = _client()
    deadline = time.monotonic() + POLL_TIMEOUT_SECONDS
    with st.spinner("Agent is working..."):
        while time.monotonic() < deadline:
            resp = client.get(f"/tasks/{task_id}")
            resp.raise_for_status()
            payload = resp.json()
            if payload["state"] in ("SUCCESS", "FAILURE"):
                return payload
            time.sleep(POLL_INTERVAL_SECONDS)
    return {"task_id": task_id, "state": "TIMEOUT", "result": None}


def _ensure_session() -> str:
    if "session_id" not in st.session_state:
        resp = _client().post("/sessions")
        resp.raise_for_status()
        st.session_state.session_id = resp.json()["session_id"]
    return st.session_state.session_id


def _new_session() -> None:
    resp = _client().post("/sessions")
    resp.raise_for_status()
    st.session_state.session_id = resp.json()["session_id"]


def render_chat_tab() -> None:
    session_id = _ensure_session()

    col1, col2 = st.columns([4, 1])
    with col1:
        st.caption(f"Session: `{session_id}`")
    with col2:
        if st.button("New session", use_container_width=True):
            _new_session()
            st.rerun()

    history = _client().get(f"/sessions/{session_id}/history").json()
    for msg in history:
        role = msg["role"]
        display_role = "assistant" if role == "assistant" else ("user" if role == "user" else role)
        with st.chat_message(display_role if display_role in ("user", "assistant") else "assistant"):
            if role == "human_reviewer":
                st.markdown(f"**[Human reviewer response]** {msg['content']}")
            else:
                st.markdown(msg["content"])

    prompt = st.chat_input("Ask the agent something...")
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        resp = _client().post(f"/sessions/{session_id}/messages", json={"message": prompt})
        resp.raise_for_status()
        task_id = resp.json()["task_id"]
        outcome = _poll_task(task_id)
        _render_outcome(outcome)
        st.rerun()


def _render_outcome(outcome: dict) -> None:
    state = outcome["state"]
    if state == "SUCCESS":
        result = outcome["result"] or {}
        if result.get("status") == "waiting_for_human":
            st.warning(
                "The agent paused this conversation for human review:\n\n"
                f"**Question:** {result.get('question')}\n\n"
                f"**Context:** {result.get('context') or '(none)'}\n\n"
                "Resolve it in the **Pending Handoffs** tab to continue."
            )
        else:
            with st.chat_message("assistant"):
                st.markdown(result.get("answer", "(no answer)"))
    elif state == "FAILURE":
        st.error(f"Task failed: {(outcome.get('result') or {}).get('error')}")
    else:
        st.error("Timed out waiting for the agent. It may still be running -- refresh in a bit.")


def render_handoffs_tab() -> None:
    st.subheader("Pending human handoffs")
    handoffs = _client().get("/handoffs").json()
    if not handoffs:
        st.info("No conversations are currently waiting for a human.")
        return

    for h in handoffs:
        with st.container(border=True):
            st.markdown(f"**Session:** `{h['session_id']}`  ·  **Opened:** {h['created_at']}")
            st.markdown(f"**Question:** {h['question']}")
            if h.get("context"):
                st.markdown(f"**Context:** {h['context']}")
            response = st.text_area("Your response", key=f"resp_{h['id']}")
            if st.button("Submit response", key=f"submit_{h['id']}"):
                if not response.strip():
                    st.warning("Enter a response first.")
                else:
                    resp = _client().post(
                        f"/handoffs/{h['session_id']}/respond", json={"response": response}
                    )
                    if resp.status_code == 409:
                        st.error(resp.json().get("detail", "Conflict"))
                    else:
                        resp.raise_for_status()
                        task_id = resp.json()["task_id"]
                        outcome = _poll_task(task_id)
                        _render_outcome(outcome)
                        st.rerun()


st.title("Multi-Agent Workflow")
st.caption("LangGraph orchestration · OpenAI/Anthropic · Postgres + Chroma memory · Redis/Celery queue")

tab_chat, tab_handoffs = st.tabs(["Chat", "Pending Handoffs"])
with tab_chat:
    render_chat_tab()
with tab_handoffs:
    render_handoffs_tab()
