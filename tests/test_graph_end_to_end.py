"""End-to-end graph tests: real Postgres checkpointer, real ToolNode
executing real tools, real MemoryManager (Postgres + Chroma) -- only the
chat model is scripted, so these tests exercise every real branch of
app/graph.py deterministically.
"""
from __future__ import annotations

import uuid

from langchain_core.messages import AIMessage
from langgraph.types import Command

from app.config import Settings
from app.graph import build_graph
from app.memory.manager import MemoryManager
from tests.fakes import scripted_model


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_tool_call_then_final_answer(settings: Settings, memory_manager: MemoryManager, checkpointer):
    scripted = scripted_model(
        iter(
            [
                AIMessage(content="", tool_calls=[{"name": "calculator", "args": {"expression": "21*2"}, "id": "c1"}]),
                AIMessage(content="21 times 2 is 42."),
            ]
        )
    )
    graph = build_graph(settings, scripted, memory_manager, checkpointer)
    thread_id = str(uuid.uuid4())
    result = graph.invoke(
        {"messages": [("human", "What is 21 times 2?")], "session_id": thread_id, "steps": 0},
        config=_thread_config(thread_id),
    )

    assert result.get("__interrupt__") is None
    tool_messages = [m for m in result["messages"] if type(m).__name__ == "ToolMessage"]
    assert tool_messages and tool_messages[0].content == "42"
    assert result["messages"][-1].content == "21 times 2 is 42."


def test_final_answer_is_written_to_long_term_memory(settings: Settings, memory_manager: MemoryManager, checkpointer):
    scripted = scripted_model(iter([AIMessage(content="The capital of France is Paris.")]))
    graph = build_graph(settings, scripted, memory_manager, checkpointer)
    thread_id = str(uuid.uuid4())
    graph.invoke(
        {"messages": [("human", "What is the capital of France?")], "session_id": thread_id, "steps": 0},
        config=_thread_config(thread_id),
    )

    hits = memory_manager.recall(query="capital of France", top_k=1)
    assert hits and "Paris" in hits[0].text


def test_human_handoff_pauses_and_resumes(settings: Settings, memory_manager: MemoryManager, checkpointer):
    scripted = scripted_model(
        iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "request_human_review",
                        "args": {"question": "Can I refund this order?", "context": "order #123"},
                        "id": "hr1",
                    }],
                ),
                AIMessage(content="Based on your approval, I refunded order #123."),
            ]
        )
    )
    graph = build_graph(settings, scripted, memory_manager, checkpointer)
    thread_id = str(uuid.uuid4())
    config = _thread_config(thread_id)

    first = graph.invoke(
        {"messages": [("human", "Can you refund order 123?")], "session_id": thread_id, "steps": 0},
        config=config,
    )
    interrupts = first.get("__interrupt__")
    assert interrupts, "expected the graph to pause on request_human_review"
    assert interrupts[0].value["question"] == "Can I refund this order?"

    second = graph.invoke(Command(resume="Yes, approved."), config=config)
    assert second.get("__interrupt__") is None
    tool_messages = [m for m in second["messages"] if type(m).__name__ == "ToolMessage"]
    assert tool_messages[-1].content == "Yes, approved."
    assert second["messages"][-1].content == "Based on your approval, I refunded order #123."


def test_step_cap_prevents_infinite_tool_loop(settings: Settings, memory_manager: MemoryManager, checkpointer):
    # The fake model always wants to call the calculator again, forever.
    # With max_planner_steps=4 (see conftest's `settings` fixture) the graph
    # must bail out to write_memory instead of looping forever.
    def infinite_calculator_calls():
        i = 0
        while True:
            i += 1
            yield AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"expression": f"{i}+1"}, "id": f"c{i}"}],
            )

    scripted = scripted_model(infinite_calculator_calls())
    graph = build_graph(settings, scripted, memory_manager, checkpointer)
    thread_id = str(uuid.uuid4())

    result = graph.invoke(
        {"messages": [("human", "keep calculating forever")], "session_id": thread_id, "steps": 0},
        config=_thread_config(thread_id),
    )
    assert result.get("__interrupt__") is None
    assert result["steps"] == settings.max_planner_steps
    # Must have terminated (not hung) -- reaching this assertion at all proves it.
    last = result["messages"][-1]
    assert type(last).__name__ == "AIMessage" and last.tool_calls
