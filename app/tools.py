"""Tools the agent can call.

Tools are built by a factory (`build_tools`) rather than declared as bare
module-level functions, because several of them need a handle on the
MemoryManager for this process (Chroma + Postgres). Each tool is a plain
Python function decorated with LangChain's `@tool`, which derives the
JSON schema the LLM sees from the type hints and docstring -- there is no
hand-rolled schema to keep in sync.

`request_human_review` is the mechanism for "hand off to a human when
unsure": it is not special-cased in the graph at all. It is just another
tool the planner LLM can choose to call (the system prompt tells it when
to reach for it). Internally it calls `langgraph.types.interrupt(...)`,
which pauses the whole graph run -- persisted via the checkpointer -- until
a human supplies an answer and the run is resumed with
`Command(resume=answer)`. Because it executes inside the prebuilt
`ToolNode` like any other tool, no special routing logic is needed; this
was verified directly against the installed langgraph version before
relying on it (see README's "Verified against installed versions" note).
"""
from __future__ import annotations

import ast
import operator as op

from langchain_core.tools import tool
from langgraph.types import interrupt

from app.memory.manager import MemoryManager

# Only these operators are permitted in `calculator`. Deliberately not
# `eval()` -- an LLM-controlled arithmetic string must not be able to reach
# arbitrary Python.
_ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


def build_tools(memory_manager: MemoryManager) -> list:
    """Return the list of LangChain tools bound to this process's memory manager."""

    @tool
    def calculator(expression: str) -> str:
        """Evaluate a basic arithmetic expression, e.g. "(42 * 7) / 3".

        Supports + - * / ** % and parentheses. Use this instead of doing
        arithmetic yourself whenever the user asks for a numeric computation.
        """
        try:
            tree = ast.parse(expression, mode="eval")
            result = _safe_eval(tree.body)
            return str(result)
        except Exception as exc:  # noqa: BLE001 - surfaced to the LLM, not raised
            return f"Error evaluating '{expression}': {exc}"

    @tool
    def search_knowledge_base(query: str, top_k: int = 4) -> str:
        """Search this agent's long-term semantic memory / knowledge base for
        facts relevant to `query`. Use this when you need context from past
        sessions or stored knowledge that isn't already in the conversation.
        Returns the top matching snippets, most relevant first.
        """
        hits = memory_manager.recall(query=query, top_k=top_k)
        if not hits:
            return "No relevant memory found."
        lines = []
        for i, hit in enumerate(hits, start=1):
            lines.append(f"[{i}] (session={hit.session_id}, score={hit.score:.3f}) {hit.text}")
        return "\n".join(lines)

    @tool
    def create_ticket(title: str, description: str, priority: str = "normal") -> str:
        """Create a work ticket for something that needs follow-up by a human
        team (e.g. a bug report, a provisioning request). This is a stand-in
        for a real ticketing-system integration (Jira/Linear/etc) -- it
        records the ticket in Postgres so the rest of the system has
        something concrete to show for "the agent took an action".
        """
        ticket_id = memory_manager.postgres.create_ticket(
            title=title, description=description, priority=priority
        )
        return f"Created ticket #{ticket_id}: '{title}' (priority={priority})"

    @tool
    def request_human_review(question: str, context: str = "") -> str:
        """Pause and hand this conversation off to a human reviewer.

        Call this when you are unsure how to proceed, when the user is
        asking for something you cannot safely or confidently decide on your
        own (e.g. it is ambiguous, high-stakes, or outside the tools you have),
        or when a tool result looks wrong/contradictory and you need a human
        judgment call before continuing. `question` is what you need the
        human to answer; `context` is any extra detail they'd need to answer
        it. Execution pauses here until a human responds -- their reply is
        returned to you as the tool result, and you should continue
        reasoning from it.
        """
        answer = interrupt({"question": question, "context": context})
        return str(answer)

    return [calculator, search_knowledge_base, create_ticket, request_human_review]


HUMAN_REVIEW_TOOL_NAME = "request_human_review"
