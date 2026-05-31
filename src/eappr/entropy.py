"""
Phase 1 / Entropy-Aware Dynamic Cut-off
========================================

Adaptive subgraph cutoff via Shannon-entropy gradient on the locally normalized PPR distribution (paper §III-A-3).

For each candidate subgraph C_k = {N_(1), …, N_(k)} sorted by π* descending:

    P_k        = Σ_{i ≤ k} π*_(i)                        (cumulative mass)
    p_i^(k)    = π*_(i) / P_k                            (local normalization)
    H(C_k)     = − Σ_{i ≤ k} p_i^(k) · log_2 p_i^(k)    (Eq. 5)
    ΔH_k       = H(C_k) − H(C_{k-1})

Dual-condition termination:

    Entropy Spike      : ΔH_k > θ_noise        — drift into noisy tail
    Mass Saturation    : P_k ≥ τ_sat           — most signal captured

When either trigger fires, the retained subgraph is C_{k-1} — the sub-graph from *one step before* the trigger, per
the paper.

Why "min_subgraph_size"?
-----------------------
H(C_1) = 0 trivially (one outcome with probability 1), so H(C_2) is almost always > θ_noise simply by going from
"no entropy" to "any entropy". The paper does not mention this corner case; we expose ``min_subgraph_size`` to skip
the trigger check until enough nodes have accumulated for ΔH_k to be meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import numpy as np


NodeId = Hashable


@dataclass
class EntropyCutoffResult:
    """Result of the dual-condition entropy cutoff."""
    candidate_nodes: list[NodeId]      # C_{k-1}, ordered by π* descending
    local_ppr: dict[NodeId, float]     # p_j over C_{k-1}, sums to 1
    entropy_trace: list[float]         # H(C_k) for every k examined
    mass_trace: list[float]            # P_k    for every k examined
    cutoff_k: int                      # k at which a trigger fired (or N)
    cutoff_reason: str                 # "entropy_spike" | "mass_saturation" | "exhausted"


def entropy_cutoff(
    ppr: dict[NodeId, float],
    *,
    theta_noise: float = 0.10,
    tau_sat: float = 0.85,
    min_subgraph_size: int = 2,
) -> EntropyCutoffResult:
    """Apply the dual-condition entropy / mass cutoff to a PPR dict.

    Args:
        ppr (dict[NodeId, float]): Full π* over V from :func:`ppr.compute_ppr`.
        theta_noise (float, optional): Entropy-spike threshold (paper symbol θ_noise). Defaults to `0.10`.
        tau_sat (float, optional): Mass-saturation threshold (paper symbol τ_sat). Defaults to `0.85`.
        min_subgraph_size (int, optional): Minimum size gate for |C_{k-1}| before termination triggers can fire.
            Trigger checks are suppressed for k < min_subgraph_size. If min_subgraph_size exceeds the total
            number of nodes, all nodes are returned. Defaults to `2`.

    Returns:
        EntropyCutoffResult: The cutoff result with the retained subgraph, local PPR, and trace data.
    """
    if not ppr:
        return EntropyCutoffResult([], {}, [], [], 0, "exhausted")

    sorted_items = sorted(ppr.items(), key=lambda kv: kv[1], reverse=True)
    sorted_nodes = [n for n, _ in sorted_items]
    sorted_pi    = np.fromiter(
        (p for _, p in sorted_items), dtype=np.float64, count=len(sorted_items)
    )
    cum_mass = np.cumsum(sorted_pi)
    N = len(sorted_nodes)

    entropy_trace: list[float] = []
    mass_trace:    list[float] = []
    prev_H = 0.0
    cutoff_k = N
    reason   = "exhausted"

    for k in range(1, N + 1):
        P_k = float(cum_mass[k - 1])
        if P_k <= 0.0:
            break

        p_local = sorted_pi[:k] / P_k
        nz = p_local > 0
        H_k = float(-(p_local[nz] * np.log2(p_local[nz])).sum())

        entropy_trace.append(H_k)
        mass_trace.append(P_k)

        if k >= max(min_subgraph_size, 2):
            dH = H_k - prev_H
            if dH > theta_noise:
                cutoff_k = k
                reason   = "entropy_spike"
                break
            if P_k >= tau_sat:
                cutoff_k = k
                reason   = "mass_saturation"
                break
        prev_H = H_k

    # Return C_{k-1} when a trigger fires; the full sorted list otherwise.
    if reason == "exhausted":
        keep_k = N
    else:
        keep_k = max(cutoff_k - 1, 1)
        keep_k = min(keep_k, N)

    retained_nodes = sorted_nodes[:keep_k]
    retained_pi    = sorted_pi[:keep_k]
    P_keep = float(retained_pi.sum())
    if P_keep > 0.0:
        local_ppr = {
            retained_nodes[i]: float(retained_pi[i] / P_keep) for i in range(keep_k)
        }
    else:
        local_ppr = {n: 0.0 for n in retained_nodes}

    return EntropyCutoffResult(
        candidate_nodes=retained_nodes,
        local_ppr=local_ppr,
        entropy_trace=entropy_trace,
        mass_trace=mass_trace,
        cutoff_k=cutoff_k,
        cutoff_reason=reason,
    )


__all__ = ["EntropyCutoffResult", "entropy_cutoff"]
