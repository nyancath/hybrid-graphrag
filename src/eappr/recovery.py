"""
Phase 1 / One-Hop Recovery Before Beam Search
==============================================

The entropy core C_{k-1} retains the highest-mass nodes but may omit *bridge entities* — intermediate nodes whose
stationary probability π* fell below the cutoff yet which lie on valid paths between retained nodes. Without them,
Phase 2 beam search cannot traverse a complete chain A → B → C when the bridge B was pruned.

This module implements paper §III-A-4: a one-hop (m = 1) expansion over C_{k-1} that recovers the immediate
neighbors of its nodes from the *global* graph, forming the working subgraph

    C⁺ = C_{k-1} ∪ N₁(C_{k-1})                                   (Eq. 7)

m = 1 follows KG2RAG, which reports one-hop expansion is sufficient and yields diminishing returns at larger hop
counts. All nodes outside C⁺ are then purged, establishing the dense environment Phase 2 walks over.

Directionality
--------------
``GraphAdapter`` exposes only outgoing edges (:meth:`get_neighbors`). A forward bridge B on a path A → B → C is the
*outgoing* neighbor of A ∈ C_{k-1}, so an outgoing one-hop expansion recovers exactly the bridges beam search
needs to traverse forward chains. Recovery therefore follows edge direction, consistent with Phase 2 traversal.

p_j for recovered bridges
-------------------------
Recovered nodes carry their (small but nonzero) *global* π* into ``working_ppr``. Phase 2 re-normalizes this map
over C⁺ (``normalize_ppr``), so bridges retain a weak topological signal rather than being scored on semantics
alone. This matches the paper's "locally normalized Phase 1 probability p_j" reading, where *local* = the working
set actually walked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Iterable

from ..graph import GraphAdapter


NodeId = Hashable


@dataclass
class RecoveryResult:
    """Output of :func:`multi_hop_recovery`.

    Attributes:
        working_nodes (list[NodeId]): C⁺ = C_{k-1} ∪ N_{m}(C_{k-1}). Core nodes first (preserving the entropy-cutoff
            π*-descending order), then recovered nodes ordered by π* descending.
        recovered_nodes (list[NodeId]): N_{m}(C_{k-1}) \\ C_{k-1} — the bridges added by expansion, π* descending.
        working_ppr (dict[NodeId, float]): Global π* restricted to C⁺ (raw, not re-normalized). Phase 2 normalizes
            this over C⁺ before interpolation. Defines ``get_ppr_score`` for the Phase 2 adapter.
    """
    working_nodes: list[NodeId]
    recovered_nodes: list[NodeId]
    working_ppr: dict[NodeId, float]


def multi_hop_recovery(
    graph: GraphAdapter,
    candidate_nodes: Iterable[NodeId],
    ppr_global: dict[NodeId, float],
    *,
    hops: int = 1,
) -> RecoveryResult:
    """Expand the entropy core C_{k-1} into the working subgraph C⁺ (paper §III-A-4, Eq. 7).

    Args:
        graph (GraphAdapter): The *full*-graph adapter (membership = V). Neighbors are read from here so bridges
            outside C_{k-1} can be recovered.
        candidate_nodes (Iterable[NodeId]): The entropy core C_{k-1}, already ordered by π* descending.
        ppr_global (dict[NodeId, float]): Full π* over V, used to score recovered bridges in ``working_ppr``.
        hops (int, optional): Expansion radius m. Defaults to `1` per KG2RAG; ``hops <= 0`` returns C_{k-1}
            unchanged.

    Returns:
        RecoveryResult: C⁺, the recovered bridge set, and the global PPR restricted to C⁺.
    """
    core = list(dict.fromkeys(candidate_nodes))
    core_set = set(core)

    recovered_set: set[NodeId] = set()
    frontier: set[NodeId] = set(core)
    for _ in range(max(hops, 0)):
        next_frontier: set[NodeId] = set()
        for node in frontier:
            for edge in graph.get_neighbors(node):
                tgt = edge.target
                if tgt not in core_set and tgt not in recovered_set:
                    next_frontier.add(tgt)
        if not next_frontier:
            break
        recovered_set |= next_frontier
        frontier = next_frontier

    recovered = sorted(recovered_set, key=lambda n: ppr_global.get(n, 0.0), reverse=True)
    working = core + recovered
    working_ppr = {n: float(ppr_global.get(n, 0.0)) for n in working}

    return RecoveryResult(
        working_nodes=working,
        recovered_nodes=recovered,
        working_ppr=working_ppr,
    )


__all__ = ["RecoveryResult", "multi_hop_recovery"]
