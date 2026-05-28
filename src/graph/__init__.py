"""
Graph Adapter Layer
===================

Cross-cutting graph abstraction shared by Phase 1 (Entropy-Aware PPR)
and Phase 2 (Vector-Guided Beam Search). Both phases consume only this
Protocol; neither imports any concrete graph backend directly.

Public API
----------
    NodeId, EdgeView, GraphAdapter            — Protocol + types
    DictGraphAdapter, NetworkXGraphAdapter    — reference adapters

To support a new backend (Neo4j, RDFlib, OpenIE store, etc.) implement
a class satisfying ``GraphAdapter``; both phases will accept it.
"""

from .adapter import (
    DictGraphAdapter,
    EdgeView,
    GraphAdapter,
    NetworkXGraphAdapter,
    NodeId,
)

__all__ = [
    "NodeId",
    "EdgeView",
    "GraphAdapter",
    "DictGraphAdapter",
    "NetworkXGraphAdapter",
]
