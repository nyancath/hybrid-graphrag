"""
settings.py
===========
Project-wide settings using pydantic-settings.

Has fallback values if not provided from .env
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

SRC_DIR: Path = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=SRC_DIR.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    data_dir: Path = SRC_DIR.parent / "data"

    # LLM_BASE_URL
    llm_base_url: str = "http://localhost:11434/v1"

    # LLM_MODEL
    llm_model: str = "llama3.2:3b"

    # EMBED_BASE_URL
    embed_base_url: str = "http://localhost:11434/v1"

    # EMBED_MODEL
    embed_model: str = "mxbai-embed-large"

    # EMBED_API_KEY — set to a real key when hitting hosted OpenAI;
    # "ollama" is a placeholder accepted by Ollama / vLLM / LiteLLM.
    embed_api_key: str = "ollama"

    # SYNONYM_THRESHOLD
    synonym_threshold: float = 0.8


settings = Settings()