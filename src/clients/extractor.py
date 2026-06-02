from openai import OpenAI
from src.settings import settings


def get_extractor_client() -> OpenAI:
    """
    Get an OpenAI client configured for Ollama.
    
    The API key is set to "ollama" as a placeholder, since Ollama does not 
    require an actual API key but the OpenAI client requires this parameter.
    
    Returns:
        OpenAI: A configured OpenAI client instance pointing to the Ollama server.
    """
    return OpenAI(base_url=settings.llm_base_url, api_key="ollama")