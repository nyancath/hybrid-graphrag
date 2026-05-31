"""
embedder.py
===========
Thin wrapper around the embedding endpoint.
Used by graph_builder.add_synonym_edges().
"""

import numpy as np
from openai import OpenAI

from src.settings import settings


def get_embed_fn():
    """
    Creates and returns an embedding function backed by the configured endpoint.

    The returned function accepts a list of strings and returns their embeddings
    as a numpy array. Batching is handled externally by the caller (graph_builder)
    so this function sends whatever list it receives in a single API call.

    Returns:
        A callable with signature (texts: list[str]) -> np.ndarray of shape (N, d)
        where N is the number of input strings and d is the embedding dimension.
    """
    client = OpenAI(
        base_url=settings.embed_base_url,
        api_key="ollama",
    )

    def embed_fn(texts: list[str]) -> np.ndarray:
        """
        Args:
            texts: list of strings to embed

        Calls the embedding endpoint with the given texts and returns
        the resulting vectors as a float32 numpy array.

        Returns:
            numpy array of shape (N, d) where N = len(texts)
        """
        response = client.embeddings.create(
            model=settings.embed_model,
            input=texts,
        )
        vecs = [item.embedding for item in response.data]
        return np.array(vecs, dtype=np.float32)

    return embed_fn