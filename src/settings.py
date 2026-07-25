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

    # LLM_API_KEY
    llm_api_key: str = "ollama"

    # JUDGE_MODEL 
    judge_model: str = "gpt-4o-mini"

    # AZURE_OPENAI_ENDPOINT
    azure_openai_endpoint: str = ""

    # AZURE_OPENAI_API_KEY
    azure_openai_api_key: str = ""

    # AZURE_OPENAI_API_VERSION
    azure_openai_api_version: str = "2024-10-21"

    # AZURE_OPENAI_DEPLOYMENT — deployment name; Azure calls pass it as `model`
    azure_openai_deployment: str = ""

    # EMBED_BASE_URL
    embed_base_url: str = "http://localhost:11434/v1"

    # EMBED_MODEL
    embed_model: str = "mxbai-embed-large"

    # EMBED_API_KEY 
    embed_api_key: str = "ollama"



settings = Settings()