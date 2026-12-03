"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "mock"
    search_backend: str = "keyword"
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    max_critic_loops: int = 2
    top_k: int = 4
    chroma_persist_dir: str = "./chroma_db"

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    project_root: Path = Path(__file__).resolve().parent.parent
    sample_docs_dir: Path = project_root / "data" / "sample_docs"
    findings_dir: Path = project_root / "data" / "findings"


@lru_cache
def get_settings() -> Settings:
    return Settings()
