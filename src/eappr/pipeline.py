"""
Phase 1 / Pipeline Orchestrator
================================

End-to-end runner for paper §III-A "Global Pruning via Entropy-Aware Personalized PageRank". Composes three stages:

    1. :func:`ppr.compute_ppr`          — Personalized PageRank
    2. :func:`entropy.entropy_cutoff`   — entropy-aware dynamic cutoff → C_{k-1}
    3. :func:`recovery.multi_hop_recovery`— m-hop bridge recovery (m=1 default) → working subgraph C⁺

into a single ``Phase1Pipeline.run`` call. The :class:`Phase1Result` returned is the exact contract Phase 2 (VGBS)
consumes:

    working_nodes : C⁺ = C_{k-1} ∪ N₁(C_{k-1}), the subgraph VGBS walks over
    working_ppr   : global π* restricted to C⁺ (VGBS re-normalizes into p_j)
    seeds         : the original seed set S

(``candidate_nodes`` / ``ppr_local`` are still exposed as the pre-recovery entropy core C_{k-1}, for diagnostics
and ablations.)

A static helper :func:`Phase1Pipeline.to_phase2_adapter` constructs a ready-to-use restricted
:class:`DictGraphAdapter` for the downstream VGBS stage, so the two phases compose without any glue code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable

from ..graph import DictGraphAdapter, GraphAdapter

from .entropy import entropy_cutoff
from .ppr import compute_ppr
from .recovery import multi_hop_recovery


NodeId = Hashable


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Phase1Config:
    """Hyper-parameters for the Phase 1 pipeline.

    Attributes:
        alpha (float, optional): PPR damping factor. Defaults to `0.85`.
        convergence_eps (float, optional): L1 residual tolerance for power iteration. Defaults to `1e-6`.
        max_iterations (int, optional): Hard cap on PPR iterations. Defaults to `100`.
        theta_noise (float, optional): Entropy-spike threshold θ_noise. Tighter values stop earlier (more
            conservative pruning); looser values let the subgraph grow longer before halting. Defaults to `0.10`.
        tau_sat (float, optional): Mass-saturation threshold τ_sat. Defaults to `0.85`.
        min_subgraph_size (int, optional): Minimum size gate for |C_{k-1}| before termination triggers can fire.
            Checks are suppressed for k < min_subgraph_size. If min_subgraph_size exceeds the total number of
            nodes in the graph, all nodes are returned. Defaults to `2`.
        recovery_hops (int, optional): One-hop recovery radius m for the working subgraph C⁺ = C_{k-1} ∪
            N_m(C_{k-1}) (paper §III-A-4). Defaults to `1` per KG2RAG; `0` disables recovery (C⁺ = C_{k-1}).
    """
    alpha: float = 0.85
    convergence_eps: float = 1e-6
    max_iterations: int = 100
    theta_noise: float = 0.10
    tau_sat: float = 0.85
    min_subgraph_size: int = 2
    recovery_hops: int = 1


# ── Result ───────────────────────────────────────────────────────────────────

@dataclass
class Phase1Result:
    """Output of :meth:`Phase1Pipeline.run`. Directly consumable by VGBS."""
    seeds: list[NodeId]
    candidate_nodes: list[NodeId]       # C_{k-1}, descending by π* (the entropy core)
    working_nodes: list[NodeId]         # C⁺ = C_{k-1} ∪ N_{m}(C_{k-1}), Phase 2 input
    recovered_nodes: list[NodeId]       # N_{m}(C_{k-1}) \ C_{k-1}, the recovered bridges
    ppr_global: dict[NodeId, float]     # full π* over V (for diagnostics)
    ppr_local: dict[NodeId, float]      # p_j over C_{k-1} (diagnostic; sums to 1)
    working_ppr: dict[NodeId, float]    # global π* restricted to C⁺ (Phase 2 input; re-normalized downstream)
    entropy_trace: list[float]          # H(C_k) examined during cutoff
    mass_trace: list[float]             # P_k    examined during cutoff
    cutoff_k: int
    cutoff_reason: str                  # entropy_spike / mass_saturation / exhausted
    stats: dict[str, Any] = field(default_factory=dict)  # telemetry bag: counts (int) + masses/ratios (float)

    # -- presentation -------------------------------------------------------

    def render_subgraph(self, node_text: dict[NodeId, str] | None = None) -> str:
        """Pretty-print C_{k-1} for log / report inspection."""
        def name(n: NodeId) -> str:
            return node_text.get(n, str(n)) if node_text else str(n)
        lines = [
            f"C_{{k-1}}  ({len(self.candidate_nodes)} nodes, "
            f"reason={self.cutoff_reason}, cutoff_k={self.cutoff_k})"
        ]
        for i, n in enumerate(self.candidate_nodes, start=1):
            lines.append(
                f"  [{i:>2}] {name(n):<32}  "
                f"π*={self.ppr_global[n]:.4f}   p_j={self.ppr_local[n]:.4f}"
            )
        return "\n".join(lines)

    def render_recovery(self, node_text: dict[NodeId, str] | None = None) -> str:
        """Pretty-print the one-hop recovery: |C_{k-1}| → |C⁺| and the recovered bridges (paper §III-A-4)."""
        def name(n: NodeId) -> str:
            return node_text.get(n, str(n)) if node_text else str(n)
        lines = [
            f"C⁺ = C_{{k-1}} ∪ N₁(C_{{k-1}})   "
            f"(|C_{{k-1}}|={len(self.candidate_nodes)}  +{len(self.recovered_nodes)} recovered  "
            f"= |C⁺|={len(self.working_nodes)})"
        ]
        if not self.recovered_nodes:
            lines.append("  (no bridges recovered)")
        for i, n in enumerate(self.recovered_nodes, start=1):
            lines.append(f"  [{i:>2}] {name(n):<32}  π*={self.ppr_global.get(n, 0.0):.4f}")
        return "\n".join(lines)

    def render_trace(self) -> str:
        """Per-k entropy / mass / ΔH table. Useful for ablations of θ_noise."""
        lines = [f"{'k':>3}  {'P_k':>8}  {'H(C_k)':>9}  {'ΔH_k':>9}"]
        prev = 0.0
        for k, (h, p) in enumerate(zip(self.entropy_trace, self.mass_trace), start=1):
            dH = h - prev
            lines.append(f"{k:>3}  {p:>8.4f}  {h:>9.4f}  {dH:>+9.4f}")
            prev = h
        return "\n".join(lines)


# ── Pipeline ─────────────────────────────────────────────────────────────────

class Phase1Pipeline:
    """Orchestrator for Entropy-Aware Personalized PageRank (paper §III-A)."""

    def __init__(self, config: Phase1Config | None = None) -> None:
        self.config = config or Phase1Config()

    def run(self, graph: GraphAdapter, seeds: Iterable[NodeId]) -> Phase1Result:
        """Run PPR + entropy cutoff over ``graph`` rooted at ``seeds``."""
        cfg = self.config
        seeds_list = list(dict.fromkeys(seeds))

        # ─── §III-A-2: PPR ───────────────────────────────────────────────
        ppr_global, ppr_stats = compute_ppr(
            graph,
            seeds_list,
            alpha=cfg.alpha,
            convergence_eps=cfg.convergence_eps,
            max_iterations=cfg.max_iterations,
        )

        # ─── §III-A-3: Entropy-aware cutoff ──────────────────────────────
        cut = entropy_cutoff(
            ppr_global,
            theta_noise=cfg.theta_noise,
            tau_sat=cfg.tau_sat,
            min_subgraph_size=cfg.min_subgraph_size,
        )

        # ─── §III-A-4: One-hop recovery → working subgraph C⁺ ────────────
        rec = multi_hop_recovery(
            graph,
            cut.candidate_nodes,
            ppr_global,
            hops=cfg.recovery_hops,
        )

        retained_mass = sum(ppr_global.get(n, 0.0) for n in cut.candidate_nodes)
        working_mass  = sum(rec.working_ppr.values())
        stats: dict[str, Any] = {}
        stats.update(ppr_stats)
        stats["full_graph_size"] = len(ppr_global)
        stats["subgraph_size"]   = len(cut.candidate_nodes)
        stats["retained_mass"]   = float(retained_mass)
        stats["compression_ratio"] = (
            float(len(cut.candidate_nodes) / max(len(ppr_global), 1))
        )
        stats["recovered_count"] = len(rec.recovered_nodes)
        stats["working_size"]    = len(rec.working_nodes)
        stats["working_mass"]    = float(working_mass)

        return Phase1Result(
            seeds=seeds_list,
            candidate_nodes=cut.candidate_nodes,
            working_nodes=rec.working_nodes,
            recovered_nodes=rec.recovered_nodes,
            ppr_global=ppr_global,
            ppr_local=cut.local_ppr,
            working_ppr=rec.working_ppr,
            entropy_trace=cut.entropy_trace,
            mass_trace=cut.mass_trace,
            cutoff_k=cut.cutoff_k,
            cutoff_reason=cut.cutoff_reason,
            stats=stats,
        )

    # ── Phase 1 → Phase 2 hand-off ─────────────────────────────────────────

    @staticmethod
    def to_phase2_adapter(
        full_adapter: DictGraphAdapter,
        result: Phase1Result,
    ) -> DictGraphAdapter:
        """Build a restricted DictGraphAdapter ready for VGBS.

        The returned adapter (a) restricts ``nodes()`` and traversal to the working subgraph C⁺ (post one-hop
        recovery), and (b) returns the global π* restricted to C⁺ via ``get_ppr_score``; VGBS re-normalizes this
        over C⁺ to obtain p_j, so recovered bridges keep a weak topological signal (paper §III-A-4).

        Args:
            full_adapter (DictGraphAdapter): The full-graph adapter from Phase 1.
            result (Phase1Result): The Phase 1 result containing the working subgraph C⁺ and its PPR.

        Returns:
            DictGraphAdapter: A new adapter restricted to C⁺ with the working PPR injected.
        """
        return full_adapter.restrict_to(
            nodes=set(result.working_nodes),
            ppr=dict(result.working_ppr),
        )


__all__ = ["Phase1Config", "Phase1Result", "Phase1Pipeline"]
