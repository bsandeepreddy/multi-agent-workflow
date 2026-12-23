"""LangGraph state schema for the agent."""
from __future__ import annotations

from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # `add_messages` is LangGraph's reducer for message lists: new messages
    # returned by a node are appended (and messages with a matching id are
    # replaced) rather than overwriting the whole list.
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    steps: int
