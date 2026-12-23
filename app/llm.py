"""Chat model construction.

We use LangChain's chat model wrappers (ChatOpenAI / ChatAnthropic) rather
than hand-rolling calls to the raw OpenAI/Anthropic SDKs. LangGraph's state
and the prebuilt ToolNode both operate on `langchain_core.messages` objects
(AIMessage, ToolMessage, ...) and expect a model exposing `.bind_tools()`
in LangChain's calling convention -- fighting that by hand-rolling raw SDK
calls would mean re-implementing tool-call message plumbing LangChain
already provides, and would be more code, not less.
"""
from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.config import Settings


def build_chat_model(settings: Settings) -> BaseChatModel:
    if settings.llm_backend == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.openai_api_key:
            raise ValueError("LLM_BACKEND=openai but OPENAI_API_KEY is not set")
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
        )
    elif settings.llm_backend == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if not settings.anthropic_api_key:
            raise ValueError("LLM_BACKEND=anthropic but ANTHROPIC_API_KEY is not set")
        return ChatAnthropic(
            model=settings.anthropic_model,
            api_key=settings.anthropic_api_key,
            temperature=settings.llm_temperature,
        )
    else:
        raise ValueError(f"Unknown llm_backend: {settings.llm_backend}")
