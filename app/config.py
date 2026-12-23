"""Central configuration, loaded once from environment / .env file."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Model providers ---
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    llm_backend: Literal["openai", "anthropic"] = "openai"
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-sonnet-4-5-20250929"
    llm_temperature: float = 0.2

    # --- Postgres ---
    postgres_dsn: str = "postgresql://agent:agent@localhost:5432/agent_workflow"

    # --- Chroma ---
    chroma_mode: Literal["http", "persistent", "ephemeral"] = "http"
    chroma_host: str = "localhost"
    chroma_port: int = 8200
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection: str = "agent_memory"

    # --- Embeddings ---
    embedding_backend: Literal["openai", "local"] = "local"
    local_embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"

    # --- Redis / Celery ---
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # --- Agent behavior ---
    max_planner_steps: int = 8
    memory_recall_top_k: int = 4

    # --- API ---
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_base_url: str = "http://localhost:8000"  # used by the Streamlit frontend


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reload_settings() -> None:
    """Clear the cached settings (useful in tests that monkeypatch env vars)."""
    get_settings.cache_clear()
