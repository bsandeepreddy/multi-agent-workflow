"""The agent graph: plan -> call tools -> (maybe pause for a human) -> answer.

    START -> retrieve_memory -> planner --(tool_calls?)--> tools -> planner
                                      \\--(no tool_calls, or step cap hit)--> write_memory -> END

`retrieve_memory` runs once per incoming human message (it sits right
after START, not in the planner/tools loop) and injects a SystemMessage
with whatever long-term memory looks relevant. `write_memory` runs once
the planner produces a final answer, and persists a summary of the
exchange back into long-term memory. The human-handoff behavior is NOT a
separate branch in this graph -- it's the `request_human_review` tool
(see app/tools.py) calling `langgraph.types.interrupt()`, executed by the
ordinary `tools` node like any other tool call. That was verified directly
against langgraph==1.3.5 rather than assumed (see README).
"""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app.config import Settings
from app.memory.manager import MemoryManager
from app.state import AgentState
from app.tools import build_tools

SYSTEM_PROMPT = """You are an autonomous assistant that plans, calls tools, \
and remembers context across sessions. Guidelines:

- Use `calculator` for arithmetic rather than computing it yourself.
- Use `search_knowledge_base` when the user references something you don't \
have in the current conversation, or when recalling past context would \
materially help.
- Use `create_ticket` to record follow-up work that needs a human team's \
action (not for answering the user directly).
- Use `request_human_review` whenever you are genuinely unsure how to \
proceed: the request is ambiguous, high-stakes, outside what your tools \
can verify, or a tool result looks wrong/contradictory. Do not guess when \
a wrong guess would matter -- escalate instead. Prefer finishing the parts \
you ARE sure about and only escalating the specific point you're unsure of.
- Give a direct, concise final answer once you have what you need. Do not \
call tools you don't need.
"""


def _last_human_message(messages: list) -> HumanMessage | None:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return m
    return None


def _last_final_ai_message(messages: list) -> AIMessage | None:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return m if not m.tool_calls else None
    return None


def build_graph(
    settings: Settings,
    chat_model: BaseChatModel,
    memory_manager: MemoryManager,
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    tools = build_tools(memory_manager)
    llm_with_tools = chat_model.bind_tools(tools)
    tool_node = ToolNode(tools)

    def retrieve_memory(state: AgentState) -> dict:
        last_human = _last_human_message(state["messages"])
        if last_human is None or not isinstance(last_human.content, str):
            return {}
        hits = memory_manager.recall(
            query=last_human.content, top_k=settings.memory_recall_top_k
        )
        if not hits:
            return {}
        bullet_list = "\n".join(f"- {hit.text}" for hit in hits)
        note = SystemMessage(
            content=(
                "Relevant long-term memory from past sessions "
                f"(may or may not be useful -- use judgment):\n{bullet_list}"
            )
        )
        return {"messages": [note]}

    def planner(state: AgentState) -> dict:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        ai_message = llm_with_tools.invoke(messages)
        return {"messages": [ai_message], "steps": state.get("steps", 0) + 1}

    def write_memory(state: AgentState) -> dict:
        last_human = _last_human_message(state["messages"])
        last_ai = _last_final_ai_message(state["messages"])
        if last_human and last_ai and isinstance(last_ai.content, str) and last_ai.content.strip():
            summary = f"User asked: {last_human.content}\nAgent answered: {last_ai.content}"
            memory_manager.remember(session_id=state["session_id"], text=summary)
        return {}

    def route_after_planner(state: AgentState) -> str:
        if state.get("steps", 0) >= settings.max_planner_steps:
            return "write_memory"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "write_memory"

    graph = StateGraph(AgentState)
    graph.add_node("retrieve_memory", retrieve_memory)
    graph.add_node("planner", planner)
    graph.add_node("tools", tool_node)
    graph.add_node("write_memory", write_memory)

    graph.add_edge(START, "retrieve_memory")
    graph.add_edge("retrieve_memory", "planner")
    graph.add_conditional_edges(
        "planner", route_after_planner, {"tools": "tools", "write_memory": "write_memory"}
    )
    graph.add_edge("tools", "planner")
    graph.add_edge("write_memory", END)

    return graph.compile(checkpointer=checkpointer)
