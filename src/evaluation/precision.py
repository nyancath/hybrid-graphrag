"""
precision.py
=================
Retrieval Precision metric for the hybrid-graphrag evaluation pipeline.

Precision = |unique retrieved entities ∩ gold entities| / |unique retrieved entities|

- Retrieved entities: all unique node names that appear across the candidate
  paths produced by vector-guided beam search (result.paths).
- Gold entities (HotpotQA): nodes whose ``question_ids`` attribute contains
  the question's qid — attached during OpenIE extraction in graph_builder.py.
- Gold entities (BioHopR): explicitly provided per question in the dataset.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx


def retrieval_precision(
    path_node_lists: list[list[str]],
    gold_entities: set[str],
) -> float:
    """Fraction of uniquely retrieved entities that are in the gold relevant set.

    Args:
        path_node_lists: All candidate paths from beam search; each path is a
            list of node names. Unique entities are pooled across all paths.
        gold_entities: Set of entity names considered relevant for this question.

    Returns:
        Float in [0, 1]. Returns 0.0 when no entities were retrieved.
    """
    retrieved: set[str] = set()
    for path in path_node_lists:
        retrieved.update(path)

    if not retrieved:
        return 0.0

    hits = retrieved & gold_entities
    return len(hits) / len(retrieved)


def _build_qid_to_nodes(G: nx.MultiDiGraph) -> dict[str, set[str]]:
    """Pre-compute qid → set of gold entity node names from question_ids attributes."""
    qid_to_nodes: dict[str, set[str]] = defaultdict(set)
    for node, attrs in G.nodes(data=True):
        for qid in attrs.get("question_ids", set()):
            qid_to_nodes[qid].add(str(node))
    return dict(qid_to_nodes)


def compute_stats(
    records: list[dict[str, Any]],
    G: nx.MultiDiGraph,
    gold_entities_map: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Compute aggregate Precision over a list of answer records.

    Args:
        records: JSONL records from run_answers.py — must contain ``qid``,
            ``path_nodes`` (list[list[str]]), and ``type`` (str | None).
        G: The NetworkX graph. Used to build gold entity sets from
            ``question_ids`` attributes when ``gold_entities_map`` is None.
        gold_entities_map: Optional pre-built {qid: set[gold_entity_name]}.
            Pass this for BioHopR (where gold entities are provided explicitly)
            or to override HotpotQA defaults. When None, falls back to the
            ``question_ids`` node attribute in G.

    Returns:
        Dict with keys:
            "overall":      mean Precision across all questions
            "by_type":      {question_type: mean Precision}
            "per_question": [{qid, type, precision, retrieved, hits}, ...]
            "n":            total number of records evaluated
    """
    if gold_entities_map is None:
        gold_entities_map = _build_qid_to_nodes(G)

    per_question: list[dict[str, Any]] = []
    by_type: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []

    for rec in records:
        qid = rec["qid"]
        path_nodes = rec.get("path_nodes", [])
        q_type = rec.get("type") or "unknown"
        gold = gold_entities_map.get(qid, set())
        score = retrieval_precision(path_nodes, gold)

        retrieved: set[str] = {n for path in path_nodes for n in path}
        hits = retrieved & gold
        per_question.append({
            "qid": qid,
            "type": q_type,
            "precision": score,
            "n_retrieved": len(retrieved),
            "n_hits": len(hits),
            "n_gold": len(gold),
        })
        all_scores.append(score)
        by_type[q_type].append(score)

    def _mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "overall": _mean(all_scores),
        "by_type": {t: _mean(scores) for t, scores in by_type.items()},
        "per_question": per_question,
        "n": len(records),
    }
