"""
Phase 2 / VGBS — Triplet Formatter and Path Data Structures
===========================================================

A :class:`ReasoningPath` is the unit of computation in the global beam. Every hop is fully traceable: source,
relation, target, the three scores that produced it (S_sem, p_j, S_total), and the per-hop log score that
contributes additively to Eq. 10. This makes the algorithm's output directly interpretable and supports ablation
studies where the researcher inspects how much of a path's total score is semantic vs. topological.

The :class:`TripletFormatter` is the only piece of the pipeline that constructs the textual triplet
``T_ij = [N_i ; R_ij ; N_j]`` (paper §III-B-2). Swapping the formatter lets the user adapt the encoding to
whichever embedding model is plugged in: natural language for general-purpose sentence encoders, bracketed
templates for KG-tuned models.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Hashable, Protocol


NodeId = Hashable


# ── Triplet text formatter ───────────────────────────────────────────────────

class TripletFormatter(Protocol):
    """Builds the contextual triplet string ``T_ij = [N_i ; R_ij ; N_j]``."""

    def __call__(self, src_text: str, rel_text: str, tgt_text: str) -> str: ...


class DefaultTripletFormatter:
    """Natural-language template: ``"{src} {rel} {tgt}"``.

    Works well with general-purpose sentence encoders (MiniLM, MPNet, BGE, E5), which were trained on free-form
    natural language.
    """

    def __call__(self, src: str, rel: str, tgt: str) -> str:
        return f"{src} {rel} {tgt}".strip()


class BracketedTripletFormatter:
    """Template with explicit role markers: ``"[H] src [R] rel [T] tgt"``.

    Preferred when the embedding model was trained on KG-style data where source / relation / target boundaries
    carry signal.
    """

    def __init__(self, template: str = "[H] {src} [R] {rel} [T] {tgt}"):
        self.template = template

    def __call__(self, src: str, rel: str, tgt: str) -> str:
        return self.template.format(src=src, rel=rel, tgt=tgt)


# ── Hop record ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HopRecord:
    """A single edge traversal with its complete score decomposition.

    Storing every component (S_sem, p_j, S_total, log) at the hop level rather than only the aggregate makes
    downstream analysis cheap: ablations of γ, per-hop attribution, and beam-trajectory inspection all read
    directly off this record.
    """
    source: NodeId
    target: NodeId
    relation: str
    sem_score: float            # S_sem(N_j)        — Eq. 8
    ppr_score: float            # p_j (normalized)  — Phase 1 contribution
    hybrid_score: float         # S_total(N_j)      — Eq. 9
    log_score: float            # log(S_total)      — additive term in Eq. 10


# ── Reasoning path ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ReasoningPath:
    """An immutable chain of HopRecords rooted at a Phase 1 seed.

    ``nodes`` is maintained explicitly so cycle detection is a single ``in`` check (O(depth), negligible for the
    paper's L ≤ 3) per candidate edge. Immutability via :func:`dataclasses.replace` guarantees that beams can be
    sorted, hashed, and shared safely across hops without defensive copies.
    """
    seed: NodeId
    nodes: tuple[NodeId, ...]
    hops: tuple[HopRecord, ...] = field(default_factory=tuple)
    cumulative_log_score: float = 0.0          # Eq. 10

    # -- construction --------------------------------------------------------

    @classmethod
    def from_seed(cls, seed: NodeId) -> "ReasoningPath":
        """Initial seed path at depth 0 with cumulative score 0.0."""
        return cls(seed=seed, nodes=(seed,), hops=(), cumulative_log_score=0.0)

    def extend(self, hop: HopRecord) -> "ReasoningPath":
        """Return a new path with one additional hop appended."""
        return replace(
            self,
            nodes=self.nodes + (hop.target,),
            hops=self.hops + (hop,),
            cumulative_log_score=self.cumulative_log_score + hop.log_score,
        )

    # -- inspection ----------------------------------------------------------

    @property
    def last_node(self) -> NodeId:
        return self.nodes[-1]

    @property
    def depth(self) -> int:
        return len(self.hops)

    def visits(self, node: NodeId) -> bool:
        return node in self.nodes

    # -- presentation --------------------------------------------------------

    def render(self, node_text: dict[NodeId, str] | None = None) -> str:
        """Format as ``EntityA --relation--> EntityB --relation--> EntityC``.

        Args:
            node_text (dict[NodeId, str] | None, optional): Maps node ids to human-readable labels; when not
                supplied, str(node) is used. Defaults to `None`.

        Returns:
            str: Human-readable chain representation.
        """
        def name(n: NodeId) -> str:
            return node_text.get(n, str(n)) if node_text else str(n)

        if not self.hops:
            return name(self.seed)
        parts: list[str] = [name(self.seed)]
        for hop in self.hops:
            parts.append(f" --{hop.relation}--> ")
            parts.append(name(hop.target))
        return "".join(parts)

    def to_dict(self) -> dict:
        """Serializable form suitable for logging / JSON dumps."""
        return {
            "seed": self.seed,
            "nodes": list(self.nodes),
            "cumulative_log_score": self.cumulative_log_score,
            "depth": self.depth,
            "hops": [
                {
                    "source": h.source,
                    "target": h.target,
                    "relation": h.relation,
                    "sem_score": h.sem_score,
                    "ppr_score": h.ppr_score,
                    "hybrid_score": h.hybrid_score,
                    "log_score": h.log_score,
                }
                for h in self.hops
            ],
        }


__all__ = [
    "NodeId",
    "TripletFormatter",
    "DefaultTripletFormatter",
    "BracketedTripletFormatter",
    "HopRecord",
    "ReasoningPath",
]
