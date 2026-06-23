"""
Seed-Node Retrieval — Relevance Scoring (paper §III-A-1, Eq. 1)
==============================================================

Pure, embedder-agnostic numeric kernels for ranking graph nodes by relevance to
a query keyword set K:

    rel(n) = max_{k ∈ K} cos( E(k), E(n) )                          (Eq. 1)

The top-|S| nodes by rel(n) become the seed set S that anchors Phase 1's
teleportation vector and Phase 2's beam. No I/O, no LLM, no graph — just numpy,
so this module is deterministic and offline-testable.
"""

from __future__ import annotations

from typing import Hashable, Sequence

import numpy as np


NodeId = Hashable


# ── Relevance (Eq. 1) ────────────────────────────────────────────────────────

def relevance_scores(keyword_vecs: np.ndarray, node_vecs: np.ndarray) -> np.ndarray:
    """Per-node max cosine over the keyword set (Eq. 1).

    Args:
        keyword_vecs (np.ndarray): (K, D) embeddings of the query keywords K.
        node_vecs (np.ndarray): (N, D) embeddings of the candidate graph nodes.

    Returns:
        np.ndarray: (N,) array; entry ``n`` is ``max_k cos(keyword_k, node_n)``.
        All zeros when there are no keywords or no nodes.

    Raises:
        ValueError: if the embedding dimensions of keywords and nodes differ.
    """
    keyword_vecs = np.asarray(keyword_vecs, dtype=np.float32)
    node_vecs = np.asarray(node_vecs, dtype=np.float32)

    n_nodes = node_vecs.shape[0]
    if keyword_vecs.size == 0 or n_nodes == 0:
        return np.zeros(n_nodes, dtype=np.float32)
    if keyword_vecs.shape[1] != node_vecs.shape[1]:
        raise ValueError(
            f"embedding dim mismatch: keywords {keyword_vecs.shape[1]} "
            f"vs nodes {node_vecs.shape[1]}"
        )

    keyword_unit = _l2_normalize(keyword_vecs)
    node_unit = _l2_normalize(node_vecs)
    cos = keyword_unit @ node_unit.T              # (K, N)
    return cos.max(axis=0).astype(np.float32)     # (N,)


# ── Top-|S| selection ────────────────────────────────────────────────────────

def select_top_seeds(
    node_ids: Sequence[NodeId],
    scores: np.ndarray,
    *,
    num_seeds: int,
    min_score: float = 0.0,
) -> list[NodeId]:
    """Pick the top-|S| nodes by relevance, highest first (Eq. 1 selection).

    Args:
        node_ids (Sequence[NodeId]): candidate node ids, row-aligned with
            ``scores``.
        scores (np.ndarray): (N,) relevance scores from :func:`relevance_scores`.
        num_seeds (int): |S|, the number of seeds to return (must be >= 1).
        min_score (float, optional): drop nodes scoring below this cosine floor.
            Defaults to `0.0`.

    Returns:
        list[NodeId]: Up to ``num_seeds`` node ids, sorted by descending score
        with a deterministic ``str(node)`` tie-break.

    Raises:
        ValueError: if ``num_seeds`` < 1 or ``node_ids``/``scores`` lengths
            disagree.
    """
    if num_seeds < 1:
        raise ValueError(f"num_seeds must be >= 1, got {num_seeds}")
    if len(node_ids) != len(scores):
        raise ValueError(
            f"node_ids/scores length mismatch: {len(node_ids)} vs {len(scores)}"
        )

    ranked = sorted(
        (
            (nid, float(s))
            for nid, s in zip(node_ids, scores)
            if float(s) >= min_score
        ),
        key=lambda pair: (pair[1], str(pair[0])),
        reverse=True,
    )
    return [nid for nid, _ in ranked[:num_seeds]]


# ── internals ────────────────────────────────────────────────────────────────

def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalize; the 1e-12 floor guards against zero vectors."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


__all__ = ["NodeId", "relevance_scores", "select_top_seeds"]
