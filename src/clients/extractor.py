from openai import OpenAI
from src.settings import settings


"""
Get LLM client for Ollama. The API key is set to "ollama" as a placeholder, since Ollama does not require an API key but a value is passed
because the OpenAI client expects it.
"""
def get_extractor_client() -> OpenAI:
    return OpenAI(base_url=settings.llm_base_url, api_key="ollama")