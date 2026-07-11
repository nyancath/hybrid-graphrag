"""
External-service clients.

* :mod:`src.clients.embedder`  — embedding Protocol and concrete backends
                                 (toy + OpenAI-compatible + SentenceTransformers).
* :mod:`src.clients.llm`      — OpenAI / AzureOpenAI factory helpers used by
                                 the OpenIE / NER extraction pipeline.
"""

from src.clients.llm import get_azure_openai_client, get_openai_client

__all__ = [
    "get_azure_openai_client",
    "get_openai_client",
]
