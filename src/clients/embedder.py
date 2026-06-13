"""
clients/embedder.py
===================
Project-wide embedding layer.

Defines the :class:`EmbeddingProvider` Protocol (consumed by VGBS, the
graph-builder's synonym finding step, and any future stage) and four concrete
implementations:

    * :class:`DeterministicHashEmbedder`   — toy / plumbing-only
    * :class:`HashingBowEmbedder`          — toy / offline demos
    * :class:`SentenceTransformerEmbedder` — local ML backend (lazy import)
    * :class:`OpenAIEmbedder`              — OpenAI-compatible HTTP backend
                                             (OpenAI, Ollama, vLLM, LiteLLM,
                                             Azure, …)

Plus a thin factory that wires the chosen backend up to :mod:`src.settings`:

    * :func:`get_embedder`  — returns an :class:`OpenAIEmbedder` instance built
                              from ``settings.embed_{model,base_url,api_key}``

Toy embedders are listed first as quick references and are imported by the
offline demos. The real network/ML backends follow.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol, runtime_checkable

import numpy as np


# ── Protocol ────────────────────────────────────────────────────────────────

@runtime_checkable
class EmbeddingProvider(Protocol):
    """Maps a batch of strings to an (N, dim) float32 array."""

    @property
    def dim(self) -> int: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


# ── Toy: deterministic hash embedder ────────────────────────────────────────

class DeterministicHashEmbedder:
    """Reproducible, zero-dependency embedder.

    Hashes each input string to seed a numpy RNG and returns a unit vector drawn from the resulting
    standard-normal distribution. Identical strings always produce identical vectors; semantically related strings
    do *not* land near each other. Useful only as a test fixture for the VGBS plumbing.
    """

    def __init__(self, dim: int = 64):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), self._dim), dtype=np.float32)
        for i, t in enumerate(texts):
            seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(self._dim).astype(np.float32)
            v /= np.linalg.norm(v) + 1e-12
            out[i] = v
        return out


# ── Toy: hashing bag-of-words embedder ──────────────────────────────────────

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class HashingBowEmbedder:
    """Token-hashing bag-of-words with L2 normalization.

    Each token is hashed into one of `dim` buckets; cosine similarity between two strings therefore reduces to a
    hash-collision-tolerant Jaccard-flavored overlap score. No vocabulary, no training, no network — yet retains
    enough signal for offline demos and quick sanity checks of the VGBS dynamics.
    """

    def __init__(self, dim: int = 1024, lowercase: bool = True):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)
        self._lower = lowercase

    @property
    def dim(self) -> int:
        return self._dim

    def _bucket(self, token: str) -> int:
        # 4-byte MD5 prefix → uniform projection into [0, dim).
        h = hashlib.md5(token.encode("utf-8")).digest()[:4]
        return int.from_bytes(h, "little") % self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in _TOKEN_RE.findall(text):
                if self._lower:
                    tok = tok.lower()
                out[i, self._bucket(tok)] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
        return out / norms


# ── Backend: SentenceTransformers (lazy) ────────────────────────────────────

class SentenceTransformerEmbedder:
    """Wrapper around the ``sentence-transformers`` library.

    The import is deferred to construction time so importing this module does not pull in torch /
    sentence-transformers; the cost is only paid when this class is actually instantiated. Any model name accepted
    by ``SentenceTransformer`` works (BGE, E5, GTE, the MiniLM family, etc.). ``normalize=True`` returns
    L2-normalized vectors so downstream cosine reduces to a dot product.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
        normalize: bool = True,
    ):
        from sentence_transformers import SentenceTransformer       # lazy
        self._model = SentenceTransformer(model_name, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())
        self._normalize = normalize

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


# ── Backend: OpenAI-compatible HTTP embedder ────────────────────────────────

# Native output dimensions for OpenAI's hosted models. Used for early dim
# resolution so the engine knows ``embedder.dim`` before the first call.
# Unknown models fall back to lazy detection on the first ``embed`` batch.
_OPENAI_NATIVE_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder:
    """OpenAI-compatible embeddings client.

    Works against any service that speaks the OpenAI ``/v1/embeddings`` protocol:

        * **OpenAI** — ``text-embedding-3-small`` (1536-dim, recommended), ``text-embedding-3-large`` (3072-dim),
          ``text-embedding-ada-002``.
        * **Ollama** — point ``base_url`` at ``http://localhost:11434/v1`` and use any local embedding model
          (e.g. ``nomic-embed-text``).
        * **LiteLLM / vLLM / Azure OpenAI** — any other compliant server.

    The ``openai`` Python SDK is imported lazily so importing this module does not pull in the SDK; the cost is
    only paid when this class is actually instantiated.

    Args:
        model (str, optional): Model identifier as accepted by the target server. Defaults to
            `"text-embedding-3-small"`.
        dimensions (int, optional): Matryoshka Representation Learning truncation. When set on a
            ``text-embedding-3`` model, the server returns a vector of exactly this size (e.g. 256, 512, 1024).
            Leave as ``None`` for the model's native dimensionality. Defaults to `None`.
        api_key (str, optional): Override for the API credential. If ``None``, falls back to the
            ``OPENAI_API_KEY`` environment variable, or to the literal ``"EMPTY"`` so that auth-less servers
            (Ollama / local vLLM) work out of the box. Defaults to `None`.
        base_url (str, optional): OpenAI-compatible endpoint. ``None`` ⇒ OpenAI's hosted API. For Ollama, use
            ``"http://localhost:11434/v1"``. Defaults to `None`.
        batch_size (int, optional): Maximum inputs per HTTP call. OpenAI's API accepts up to 2048; Ollama is
            lower. Defaults to `1024`.
        max_retries (int, optional): Forwarded to ``openai.OpenAI`` — retries on 429 / 5xx with exponential
            backoff. Defaults to `6`.
        timeout (float, optional): Per-request timeout in seconds. Defaults to `60.0`.
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        dimensions: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 1024,
        max_retries: int = 6,
        timeout: float = 60.0,
    ) -> None:
        from openai import OpenAI                                    # lazy import

        # Auth-less local servers (Ollama, vLLM) reject ``None`` but accept any non-empty string. The SDK also
        # enforces presence of *some* key.
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"

        client_kwargs: dict[str, object] = {
            "api_key": resolved_key,
            "max_retries": max_retries,
            "timeout": timeout,
        }
        if base_url is not None:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

        self._model = model
        self._dim_param = dimensions
        self._batch_size = int(batch_size)

        # Resolve dim eagerly when we can (known native model, or explicit MRL truncation). Otherwise defer
        # to the first ``embed`` call.
        if dimensions is not None:
            self._dim: int | None = int(dimensions)
        else:
            self._dim = _OPENAI_NATIVE_DIMS.get(model)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self._call_api(["probe"])[0])
        return self._dim

    # -- internals ----------------------------------------------------------

    def _call_api(self, batch: list[str]) -> list[list[float]]:
        """Issue one HTTP round-trip and return embeddings aligned with ``batch``.

        Args:
            batch (list[str]): Texts to embed in a single call. Caller is responsible for respecting
                ``self._batch_size``.

        Returns:
            list[list[float]]: One embedding per input, in the same order as ``batch``.
        """
        kwargs: dict[str, object] = {"model": self._model, "input": batch}
        if self._dim_param is not None:
            kwargs["dimensions"] = self._dim_param
        resp = self._client.embeddings.create(**kwargs)
        # Preserve request order — the API guarantees it but we sort defensively in case a proxy reorders.
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]

    # -- public API ---------------------------------------------------------

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed ``texts`` in ``batch_size``-sized HTTP calls.

        Args:
            texts (list[str]): Strings to embed. May be empty; may exceed ``batch_size`` (auto-chunked).

        Returns:
            np.ndarray: A contiguous ``(len(texts), dim)`` float32 array, row-aligned with ``texts``.
        """
        if not texts:
            return np.empty((0, self._dim or 0), dtype=np.float32)
        out: list[list[float]] = []
        bs = self._batch_size
        for i in range(0, len(texts), bs):
            out.extend(self._call_api(texts[i : i + bs]))
        arr = np.asarray(out, dtype=np.float32)
        # Latch in the dim now that we have ground truth.
        if self._dim is None and arr.size:
            self._dim = arr.shape[1]
        return arr


# ── Project factories (wire settings → OpenAIEmbedder) ──────────────────────

def get_embedder() -> OpenAIEmbedder:
    """Construct an :class:`OpenAIEmbedder` configured from project settings.

    Returns:
        OpenAIEmbedder: A ready-to-use embedder pointing at the configured
        OpenAI-compatible endpoint.
    """
    from src.settings import settings                                 # lazy: avoid import-time .env load in tests

    return OpenAIEmbedder(
        model=settings.embed_model,
        base_url=settings.embed_base_url,
        api_key=settings.embed_api_key,
    )


__all__ = [
    # protocol
    "EmbeddingProvider",
    # toy embedders
    "DeterministicHashEmbedder",
    "HashingBowEmbedder",
    # real backends
    "SentenceTransformerEmbedder",
    "OpenAIEmbedder",
    # factory
    "get_embedder",
]
