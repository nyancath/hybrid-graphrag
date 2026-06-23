"""
Phase 2 / VGBS — Embedding Cache
================================

Within a single VGBS run, the same triplet string ``T_ij`` often
appears across many beam paths and even across hops — e.g., parallel
relations between the same entity pair, or sub-paths that re-enter a
hub node. The cache memoizes ``E(T_ij)`` keyed by the SHA-1 of the
string, so the embedding model is invoked at most once per *unique*
triplet, not once per *occurrence*.

The cache is intentionally process-local. To share across runs,
either pass a pre-populated cache to :class:`VectorGuidedBeamSearch`,
or wrap this class with a disk-backed store (e.g., diskcache, sqlite,
Redis) using the same `key(text)` contract.
"""

from __future__ import annotations

import hashlib

import numpy as np


class EmbeddingCache:
    """Content-addressed cache for ``E(T_ij)`` vectors."""

    def __init__(self) -> None:
        self._store: dict[str, np.ndarray] = {}

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def get(self, text: str) -> np.ndarray | None:
        return self._store.get(self.key(text))

    def put(self, text: str, vec: np.ndarray) -> None:
        # Store an owned copy: iterating a 2-D embedding batch yields row *views*
        # that share the source buffer. An embedder that reuses its output buffer
        # across calls would otherwise silently corrupt previously cached vectors.
        self._store[self.key(text)] = np.array(vec, dtype=np.float32, copy=True)

    def __contains__(self, text: str) -> bool:
        return self.key(text) in self._store

    def __len__(self) -> int:
        return len(self._store)

    def clear(self) -> None:
        self._store.clear()


__all__ = ["EmbeddingCache"]
