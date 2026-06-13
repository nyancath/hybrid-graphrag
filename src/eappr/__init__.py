"""
Phase 1 of Hybrid GraphRAG — Entropy-Aware Personalized PageRank (EAPPR)
========================================================================

Global pruning of a knowledge graph into a
candidate subgraph C_{k-1} via Personalized PageRank followed by an
adaptive Shannon-entropy cutoff. The result is the exact input contract
of Phase 2 (VGBS): C_{k-1}, locally normalized p_j, and the seed set.

Quickstart
----------
    from src.graph import DictGraphAdapter
    from src.eappr import Phase1Pipeline, Phase1Config

    graph    = DictGraphAdapter(adjacency=..., node_text=...)    # full V
    pipeline = Phase1Pipeline(Phase1Config(alpha=0.85, tau_sat=0.85))
    result   = pipeline.run(graph=graph, seeds=["marie_curie"])

    # Hand off to Phase 2
    g2 = Phase1Pipeline.to_phase2_adapter(graph, result)
"""

from .entropy import EntropyCutoffResult, entropy_cutoff
from .pipeline import Phase1Config, Phase1Pipeline, Phase1Result
from .ppr import compute_ppr
from .recovery import RecoveryResult, multi_hop_recovery

__all__ = [
    "compute_ppr",
    "entropy_cutoff",
    "EntropyCutoffResult",
    "multi_hop_recovery",
    "RecoveryResult",
    "Phase1Config",
    "Phase1Pipeline",
    "Phase1Result",
]
