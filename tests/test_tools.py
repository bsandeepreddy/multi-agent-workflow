from __future__ import annotations

import pytest

from app.memory.manager import MemoryManager
from app.tools import build_tools


def test_calculator_basic_arithmetic(memory_manager: MemoryManager):
    tools = {t.name: t for t in build_tools(memory_manager)}
    result = tools["calculator"].invoke({"expression": "(42 * 7) / 3"})
    assert result == str((42 * 7) / 3)


def test_calculator_rejects_unsupported_expression(memory_manager: MemoryManager):
    tools = {t.name: t for t in build_tools(memory_manager)}
    result = tools["calculator"].invoke({"expression": "__import__('os').system('echo pwned')"})
    assert "Error" in result


def test_create_ticket_persists_to_postgres(memory_manager: MemoryManager):
    tools = {t.name: t for t in build_tools(memory_manager)}
    result = tools["create_ticket"].invoke(
        {"title": "Broken widget", "description": "Widget is broken", "priority": "high"}
    )
    assert "Created ticket #" in result
    assert "Broken widget" in result


def test_search_knowledge_base_returns_remembered_fact(memory_manager: MemoryManager):
    memory_manager.remember(session_id="s1", text="The deployment runbook lives in the ops repo.")
    tools = {t.name: t for t in build_tools(memory_manager)}
    result = tools["search_knowledge_base"].invoke({"query": "where is the deployment runbook", "top_k": 3})
    assert "deployment runbook" in result


def test_search_knowledge_base_empty_memory_says_so(memory_manager: MemoryManager):
    tools = {t.name: t for t in build_tools(memory_manager)}
    result = tools["search_knowledge_base"].invoke({"query": "anything at all, nothing stored yet"})
    assert result == "No relevant memory found."
