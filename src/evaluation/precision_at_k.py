"""
precision_at_k.py
=================
Precision@K retrieval metric for the hybrid-graphrag evaluation pipeline.

A reasoning path is *relevant* for question q if at least one of its nodes
carries q's qid in its ``question_ids`` attribute — meaning that node was
derived from a supporting sentence for that question during graph construction.

P@K = (# of top-K paths that contain ≥1 relevant node) / K
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx


def precision_at_k(
    path_node_lists: list[list[str]],
    relevant_nodes: set[str],
    k: int,
) -> float:
    """Fraction of the top-K paths that contain at least one relevant node.

    Args:
        path_node_lists: Ordered list of paths; each path is a list of node names.
            Already ranked best-first (as returned by the beam search).
        relevant_nodes: Set of node names that are supporting-fact nodes for
            this question (i.e. have the question's qid in their question_ids).
        k: Cutoff. Only the first k paths are considered.

    Returns:
        Float in [0, 1]. Returns 0.0 when path_node_lists is empty or k == 0.
    """
    top_k = path_node_lists[:k]
    if not top_k:
        return 0.0
    hits = sum(
        1 for path in top_k
        if any(node in relevant_nodes for node in path)
    )
    return hits / len(top_k)


def _build_qid_to_nodes(G: nx.MultiDiGraph) -> dict[str, set[str]]:
    """Pre-compute a mapping from qid → set of supporting-fact node names."""
    qid_to_nodes: dict[str, set[str]] = defaultdict(set)
    for node, attrs in G.nodes(data=True):
        for qid in attrs.get("question_ids", set()):
            qid_to_nodes[qid].add(str(node))
    return dict(qid_to_nodes)


def compute_stats(
    records: list[dict[str, Any]],
    G: nx.MultiDiGraph,
    ks: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute aggregate Precision@K over a list of answer records.

    Args:
        records: JSONL records from run_answers.py — must contain ``qid``,
            ``path_nodes`` (list[list[str]]), and ``type`` (str | None).
        G: The NetworkX graph used for retrieval (provides question_ids on nodes).
        ks: K values to evaluate.

    Returns:
        Dict with keys:
            "overall": {k: mean_P@k, ...}
            "by_type": {question_type: {k: mean_P@k, ...}, ...}
            "per_question": [{qid, type, scores: {k: P@k}}, ...]
    """
    qid_to_nodes = _build_qid_to_nodes(G)

    per_question: list[dict[str, Any]] = []
    by_type: dict[str, list[dict[int, float]]] = defaultdict(list)
    overall: list[dict[int, float]] = []

    for rec in records:
        qid = rec["qid"]
        path_nodes = rec.get("path_nodes", [])
        q_type = rec.get("type") or "unknown"
        relevant = qid_to_nodes.get(qid, set())

        scores = {k: precision_at_k(path_nodes, relevant, k) for k in ks}
        per_question.append({"qid": qid, "type": q_type, "scores": scores})
        overall.append(scores)
        by_type[q_type].append(scores)

    def _mean(score_list: list[dict[int, float]], k: int) -> float:
        vals = [s[k] for s in score_list]
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "overall": {k: _mean(overall, k) for k in ks},
        "by_type": {
            q_type: {k: _mean(scores, k) for k in ks}
            for q_type, scores in by_type.items()
        },
        "per_question": per_question,
    }
