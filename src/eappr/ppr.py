"""
Phase 1 / Personalized PageRank
================================

Standard column-stochastic Personalized PageRank by power iteration (paper §III-A-2). The graph backend is
abstracted via the :class:`vgbs.graph.GraphAdapter` Protocol — Phase 1 never touches a concrete storage format
directly.

Mathematics
-----------
With node set V (|V| = N) and out-degree-normalized transition matrix M (column-stochastic,
M[j, i] = 1 / deg_out(i) if i → j else 0):

    v_i        = 1/|S| if i ∈ S, else 0            seed teleport
    π^(t+1)    = α (M π^(t) + d^T π^(t) · v) + (1 - α) v       (Eq. 3)
    convergence: ||π^(t+1) − π^(t)||_1 < ε

Eq. 3 is the dangling-node-corrected form of the basic update in Eq. 2. Dangling nodes (deg_out = 0) redirect their
probability mass to the teleport vector ``v`` so that M acts as a true column-stochastic operator on the active
subspace. Without this step π would slowly leak mass to zero whenever a random walker reaches a sink.
"""

from __future__ import annotations

from typing import Hashable, Iterable

import numpy as np
import scipy.sparse as sp

from ..graph import GraphAdapter


NodeId = Hashable


def compute_ppr(
    graph: GraphAdapter,
    seeds: Iterable[NodeId],
    *,
    alpha: float = 0.85,
    convergence_eps: float = 1e-6,
    max_iterations: int = 100,
) -> tuple[dict[NodeId, float], dict[str, float]]:
    """Power-iterate Personalized PageRank rooted at ``seeds``.

    Args:
        graph (GraphAdapter): Any GraphAdapter; ``graph.nodes()`` is taken as V and must return the full vertex
            set for Phase 1.
        seeds (Iterable[NodeId]): Seed nodes S extracted from the user query. Must intersect V.
        alpha (float, optional): Damping factor α. Defaults to `0.85`.
        convergence_eps (float, optional): L1 residual tolerance for declaring convergence. Defaults to `1e-6`.
        max_iterations (int, optional): Hard cap on power iterations; usually << max needed at α=0.85.
            Defaults to `100`.

    Returns:
        tuple[dict[NodeId, float], dict[str, float]]: A ``(ppr, stats)`` pair where ``ppr`` maps every node in V
            to its stationary probability π*, and ``stats`` captures telemetry useful for benchmarking and
            regression tests.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    # ── Index nodes ─────────────────────────────────────────────────────
    nodes = list(graph.nodes())
    N = len(nodes)
    if N == 0:
        return {}, {"nodes": 0.0, "iterations": 0.0}

    idx: dict[NodeId, int] = {n: i for i, n in enumerate(nodes)}

    # ── Build column-stochastic M as CSR for fast matvec ────────────────
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    dangling = np.zeros(N, dtype=bool)

    for src in nodes:
        i = idx[src]
        out_targets = [
            idx[e.target] for e in graph.get_neighbors(src) if e.target in idx
        ]
        if not out_targets:
            dangling[i] = True
            continue
        w = 1.0 / len(out_targets)
        for j in out_targets:
            rows.append(j)  # row = target  (column-stochastic)
            cols.append(i)  # col = source
            data.append(w)

    M = sp.csr_matrix((data, (rows, cols)), shape=(N, N), dtype=np.float64)

    # ── Build teleport vector v ──────────────────────────────────────────
    seed_idx = [idx[s] for s in dict.fromkeys(seeds) if s in idx]
    if not seed_idx:
        raise ValueError("No seeds intersect graph.nodes(); cannot run PPR.")
    v = np.zeros(N, dtype=np.float64)
    v[seed_idx] = 1.0 / len(seed_idx)

    # ── Power iteration ──────────────────────────────────────────────────
    pi = v.copy()  # π^(0) = v  (paper §III-A-2)
    residual = float("inf")
    iters = 0

    for iters in range(1, max_iterations + 1):
        # Mass currently sitting in dangling nodes is redirected to v.
        dangling_mass = float(pi[dangling].sum())
        pi_new = alpha * (M @ pi + dangling_mass * v) + (1.0 - alpha) * v

        # Defensive renormalization against accumulating floating-point drift.
        s = pi_new.sum()
        if s > 0.0:
            pi_new /= s

        residual = float(np.abs(pi_new - pi).sum())
        pi = pi_new
        if residual < convergence_eps:
            break

    ppr = {nodes[i]: float(pi[i]) for i in range(N)}
    stats = {
        "nodes": float(N),
        "edges": float(len(data)),
        "dangling_nodes": float(dangling.sum()),
        "iterations": float(iters),
        "residual": float(residual),
        "converged": float(residual < convergence_eps),
    }
    return ppr, stats


__all__ = ["compute_ppr"]
