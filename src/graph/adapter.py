"""
Graph Adapter Interface
=======================

Defines the *minimal* graph contract shared by both phases of Hybrid GraphRAG. Algorithms in :mod:`src.eappr`
(Phase 1: Entropy-Aware PPR) and :mod:`src.vgbs` (Phase 2: Vector-Guided Beam Search) depend only on this
Protocol, never on a concrete backend. Plugging in NetworkX, Neo4j, RDFlib, an OpenIE triplet store, or a custom
in-memory structure is a matter of writing a thin adapter that satisfies the Protocol.

Required operations
-------------------
    get_neighbors(node)   outgoing edges of ``node`` within membership
    get_edge(src, tgt)    all edges from src to tgt (multi-graph aware)
    get_node_text(node)   human-readable surface form for N_i
    get_edge_text(edge)   human-readable surface form for R_ij
    get_ppr_score(node)   Phase 1 PPR score π*_j (0 before Phase 1)
    contains_node(node)   membership test
    nodes()               iterate over visible nodes

Membership semantics
--------------------
The same adapter is used for both phases; what changes is *which* set of nodes is visible:

    Phase 1 :  membership = V         (the full graph)
    Phase 2 :  membership = C_{k-1}   (post-pruning candidate subgraph)

For dict- and networkx-backed adapters, :meth:`restrict_to` produces a new adapter restricted to a given node
set — this is the Phase 1 → Phase 2 hand-off.

``EdgeView`` is the lightweight structural pointer the algorithms carry around. Backends that need richer payloads
(provenance, weights, edge types) should keep them in their own storage and resolve via ``get_edge_text`` /
``get_node_text``, or attach them to ``EdgeView.metadata`` (excluded from equality and hashing).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Protocol, runtime_checkable
import numpy as np


NodeId = Hashable


# ── Edge record ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EdgeView:
    """A directed edge yielded by a GraphAdapter.

    Attributes:
        source (NodeId): N_i (tail).
        target (NodeId): N_j (head).
        relation (str): Surface form of R_ij; backends may put a URI here and resolve the label inside
            :meth:`GraphAdapter.get_edge_text`.
        edge_id (Any, optional): Optional backend-specific identifier — required only for multi-graphs where
            parallel edges must be distinguished. Defaults to `None`.
        metadata (dict[str, Any], optional): Opaque payload (provenance, weight, type, …); excluded from
            equality / hashing so EdgeView remains usable as a dict key. Defaults to `{}`.
    """
    source: NodeId
    target: NodeId
    relation: str
    edge_id: Any = None
    metadata: dict[str, Any] = field(default_factory=dict, compare=False)


# ── Adapter Protocol ─────────────────────────────────────────────────────────

@runtime_checkable
class GraphAdapter(Protocol):
    """Backend-agnostic graph contract used by Phase 1 and Phase 2."""

    def get_neighbors(self, node: NodeId) -> Iterable[EdgeView]: ...
    def get_edge(self, source: NodeId, target: NodeId) -> Iterable[EdgeView]: ...
    def get_node_text(self, node: NodeId) -> str: ...
    def get_edge_text(self, edge: EdgeView) -> str: ...
    def get_ppr_score(self, node: NodeId) -> float: ...
    def contains_node(self, node: NodeId) -> bool: ...
    def nodes(self) -> Iterable[NodeId]: ...
    def get_node_embedding(self, node: NodeId) -> np.ndarray | None: ...


# ── Reference adapter: in-memory dictionary graph ────────────────────────────

@dataclass
class DictGraphAdapter:
    """Concrete adapter over plain Python dicts.

    Serves as (a) the reference implementation of the GraphAdapter Protocol, (b) the backing store for unit tests
    and toy demos, and (c) a starting point when adapting a new backend.

    Edges are stored per source as tuples of ``(target, relation, edge_id)``.

    Membership semantics: ``node_set`` defines which nodes are *visible* through this adapter.

    * For Phase 1, omit ``node_set`` and ``ppr``; membership defaults to every node referenced anywhere (adjacency
      keys + edge targets + node_text keys), i.e., the full graph V.
    * For Phase 2, use :meth:`restrict_to` to obtain a new adapter restricted to C_{k-1} with the locally
      normalized PPR injected.
    """
    adjacency: dict[NodeId, list[tuple[NodeId, str, Any]]]
    node_text: dict[NodeId, str] = field(default_factory=dict)
    ppr: dict[NodeId, float] = field(default_factory=dict)
    node_set: set[NodeId] | None = None
    node_embeddings: dict[NodeId, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Normalize the membership set. When unspecified, infer it from
        # every node referenced by the data (sources, targets, text, ppr).
        if self.node_set is None:
            ns: set[NodeId] = set(self.adjacency.keys())
            for edges in self.adjacency.values():
                for tgt, _rel, _eid in edges:
                    ns.add(tgt)
            ns.update(self.node_text.keys())
            ns.update(self.ppr.keys())
            self.node_set = ns
        else:
            self.node_set = set(self.node_set)

    # -- traversal ----------------------------------------------------------

    def get_neighbors(self, node: NodeId) -> Iterable[EdgeView]:
        members = self.node_set                            # local alias
        for tgt, rel, eid in self.adjacency.get(node, []):
            if tgt in members:
                yield EdgeView(source=node, target=tgt, relation=rel, edge_id=eid)

    def get_edge(self, source: NodeId, target: NodeId) -> Iterable[EdgeView]:
        members = self.node_set
        for tgt, rel, eid in self.adjacency.get(source, []):
            if tgt == target and tgt in members:
                yield EdgeView(source=source, target=tgt, relation=rel, edge_id=eid)

    # -- attributes ---------------------------------------------------------

    def get_node_text(self, node: NodeId) -> str:
        return self.node_text.get(node, str(node))

    def get_edge_text(self, edge: EdgeView) -> str:
        return edge.relation

    def get_ppr_score(self, node: NodeId) -> float:
        return float(self.ppr.get(node, 0.0))

    def contains_node(self, node: NodeId) -> bool:
        return node in self.node_set

    def nodes(self) -> Iterable[NodeId]:
        return iter(self.node_set)

    def get_node_embedding(self, node: NodeId) -> np.ndarray | None:
        return self.node_embeddings.get(node)

    # -- restriction (Phase 1 → Phase 2 hand-off) ---------------------------

    def restrict_to(
        self,
        nodes: Iterable[NodeId],
        ppr: dict[NodeId, float] | None = None,
    ) -> "DictGraphAdapter":
        """Return a new adapter whose membership is ``nodes``.

        Args:
            nodes (Iterable[NodeId]): The node set to restrict membership to.
            ppr (dict[NodeId, float] | None, optional): Replaces the existing PPR map; if omitted, the parent
                adapter's PPR is reused (restricted to the new node set). Defaults to `None`.

        Returns:
            DictGraphAdapter: A new adapter restricted to the given node set.
        """
        node_set = set(nodes)
        if ppr is None:
            ppr = {n: self.ppr.get(n, 0.0) for n in node_set}
        return DictGraphAdapter(
            adjacency=self.adjacency,
            node_text=self.node_text,
            ppr=ppr,
            node_set=node_set,
            node_embeddings=self.node_embeddings,
        )


# ── Convenience adapter: networkx.{Di,MultiDi}Graph ──────────────────────────

class NetworkXGraphAdapter:
    """Adapter over a networkx DiGraph or MultiDiGraph.

    Provided as a second worked example to demonstrate that the Protocol accommodates richer backends with
    multi-edge support. Edge relations are read from edge attribute ``relation_attr`` (default ``'relation'``);
    node surface forms are read from node attribute ``text_attr`` (default ``'text'``).

    The PPR map is supplied externally — Phase 1 owns its computation and Phase 2 consumes it without
    recomputation.
    """

    def __init__(
        self,
        graph: Any,                              # nx.DiGraph | nx.MultiDiGraph
        ppr: dict[NodeId, float] | None = None,
        *,
        node_set: Iterable[NodeId] | None = None,
        relation_attr: str = "relation",
        text_attr: str = "text",
        embedding_attr: str = "embedding",
    ):
        self.graph = graph
        self.ppr = ppr if ppr is not None else {}
        # Membership: explicit `node_set` if given, else all nodes in the graph.
        self.node_set = set(node_set) if node_set is not None else set(graph.nodes())
        self.relation_attr = relation_attr
        self.text_attr = text_attr
        self.embedding_attr = embedding_attr

    def _is_multi(self) -> bool:
        return bool(getattr(self.graph, "is_multigraph", lambda: False)())

    def get_neighbors(self, node: NodeId) -> Iterable[EdgeView]:
        """Yield out- *and* in-edges, making traversal effectively undirected.

        An OpenIE triple store is directed by construction, but that direction reflects surface phrasing, not
        reachability: ``Animorphs --is told in--> first person`` makes ``first person`` a sink. Following
        out-edges only turns every tail-only node into a dead end — ~64% of nodes on the HotpotQA graph — which
        collapses PPR onto the teleport vector and leaves VGBS nothing to walk. In-edges are yielded reversed,
        tagged ``(inverse)`` so a rendered chain stays truthful about which way the original triple pointed.
        """
        g = self.graph
        if not g.has_node(node):
            return
        members = self.node_set
        rel = self.relation_attr
        if self._is_multi():
            for _, tgt, key, data in g.out_edges(node, keys=True, data=True):
                if tgt in members:
                    yield EdgeView(node, tgt, str(data.get(rel, "")), edge_id=key)
            for src, _, key, data in g.in_edges(node, keys=True, data=True):
                if src in members:
                    yield EdgeView(node, src, f"{data.get(rel, '')} (inverse)",
                                   edge_id=key, metadata={"inverse": True})
        else:
            for _, tgt, data in g.out_edges(node, data=True):
                if tgt in members:
                    yield EdgeView(node, tgt, str(data.get(rel, "")))
            for src, _, data in g.in_edges(node, data=True):
                if src in members:
                    yield EdgeView(node, src, f"{data.get(rel, '')} (inverse)",
                                   metadata={"inverse": True})

    def get_edge(self, source: NodeId, target: NodeId) -> Iterable[EdgeView]:
        for e in self.get_neighbors(source):
            if e.target == target:
                yield e

    def get_node_text(self, node: NodeId) -> str:
        if not self.graph.has_node(node):
            return str(node)
        return str(self.graph.nodes[node].get(self.text_attr, node))

    def get_edge_text(self, edge: EdgeView) -> str:
        return edge.relation

    def get_ppr_score(self, node: NodeId) -> float:
        return float(self.ppr.get(node, 0.0))

    def contains_node(self, node: NodeId) -> bool:
        return node in self.node_set

    def nodes(self) -> Iterable[NodeId]:
        return iter(self.node_set)

    def get_node_embedding(self, node: NodeId) -> np.ndarray | None:
        if not self.graph.has_node(node):
            return None
        return self.graph.nodes[node].get(self.embedding_attr)

    def restrict_to(
        self,
        nodes: Iterable[NodeId],
        ppr: dict[NodeId, float] | None = None,
    ) -> "NetworkXGraphAdapter":
        node_set = set(nodes)
        if ppr is None:
            ppr = {n: self.ppr.get(n, 0.0) for n in node_set}
        return NetworkXGraphAdapter(
            self.graph,
            ppr,
            node_set=node_set,
            relation_attr=self.relation_attr,
            text_attr=self.text_attr,
            embedding_attr=self.embedding_attr,
        )


__all__ = [
    "NodeId",
    "EdgeView",
    "GraphAdapter",
    "DictGraphAdapter",
    "NetworkXGraphAdapter",
]
