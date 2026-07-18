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

    return keyword_node_cosines(keyword_vecs, node_vecs).max(axis=0).astype(np.float32)


def keyword_node_cosines(keyword_vecs: np.ndarray, node_vecs: np.ndarray) -> np.ndarray:
    """Full (K, N) cosine matrix — Eq. 1 before the max-pool collapses it.

    :func:`relevance_scores` reduces this to per-node relevance. Seed *selection* needs the
    un-collapsed matrix: max-pooling forgets which keyword matched, so a global top-|S| cannot
    tell "five nodes around one keyword" from "one node for each of five keywords".

    Args:
        keyword_vecs (np.ndarray): (K, D) embeddings of the query keywords K.
        node_vecs (np.ndarray): (N, D) embeddings of the candidate graph nodes.

    Returns:
        np.ndarray: (K, N) cosine similarities; shape (0, N) when there are no keywords.
    """
    keyword_vecs = np.asarray(keyword_vecs, dtype=np.float32)
    node_vecs = np.asarray(node_vecs, dtype=np.float32)
    if keyword_vecs.size == 0 or node_vecs.shape[0] == 0:
        return np.zeros((0, node_vecs.shape[0]), dtype=np.float32)
    return _l2_normalize(keyword_vecs) @ _l2_normalize(node_vecs).T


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


def select_seeds_round_robin(
    node_ids: Sequence[NodeId],
    cos: np.ndarray,
    *,
    num_seeds: int,
    min_score: float = 0.0,
) -> list[NodeId]:
    """Pick top-|S| with guaranteed per-keyword coverage.

    A global top-|S| over max-pooled relevance lets one keyword win every slot: if the query
    says "Scott Derrickson" and "Ed Wood" and the graph happens to hold five near-duplicates
    of the first, all |S| seeds land on one side of the bridge and PPR never reaches the
    other. Multi-hop needs an anchor per hop, so allocate round-robin — each keyword takes its
    best not-yet-taken node in turn — and only then fall back to global rank for leftover
    slots (fewer keywords than seeds, or a keyword whose matches are all below the floor).

    Args:
        node_ids (Sequence[NodeId]): candidate node ids, aligned with ``cos`` columns.
        cos (np.ndarray): (K, N) matrix from :func:`keyword_node_cosines`.
        num_seeds (int): |S|, the number of seeds to return (must be >= 1).
        min_score (float, optional): cosine floor; nodes below it are never seeded.
            Defaults to `0.0`.

    Returns:
        list[NodeId]: up to ``num_seeds`` node ids. Round-robin picks come first (so the
        strongest anchor per keyword survives a downstream truncation), then global fill.

    Raises:
        ValueError: if ``num_seeds`` < 1, or ``cos`` columns do not align with ``node_ids``.
    """
    if num_seeds < 1:
        raise ValueError(f"num_seeds must be >= 1, got {num_seeds}")
    if cos.ndim != 2 or cos.shape[1] != len(node_ids):
        raise ValueError(
            f"cos must be (K, {len(node_ids)}), got {cos.shape}"
        )
    if cos.shape[0] == 0:
        return []

    # Per keyword, its candidate nodes best-first — materialized once, then consumed lazily
    # by the round-robin so a keyword whose top pick is taken falls through to its next.
    order = np.argsort(-cos, axis=1)
    cursors = [0] * cos.shape[0]
    taken: dict[NodeId, None] = {}          # dict, not set: insertion order is the result order

    while len(taken) < num_seeds:
        progressed = False
        for k in range(cos.shape[0]):
            if len(taken) >= num_seeds:
                break
            while cursors[k] < len(node_ids):
                idx = int(order[k, cursors[k]])
                cursors[k] += 1
                if float(cos[k, idx]) < min_score:
                    cursors[k] = len(node_ids)   # sorted desc: nothing below will qualify
                    break
                nid = node_ids[idx]
                if nid not in taken:
                    taken[nid] = None
                    progressed = True
                    break
        if not progressed:                       # every keyword exhausted
            break

    if len(taken) < num_seeds:
        for nid in select_top_seeds(
            node_ids, cos.max(axis=0), num_seeds=num_seeds, min_score=min_score
        ):
            if len(taken) >= num_seeds:
                break
            taken.setdefault(nid, None)

    return list(taken)


# ── internals ────────────────────────────────────────────────────────────────

def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalize; the 1e-12 floor guards against zero vectors."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12
    return mat / norms


__all__ = ["NodeId", "relevance_scores", "select_top_seeds"]
