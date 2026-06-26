"""
Phase 2 / VGBS — Scoring Primitives
===================================

Numerical kernels of the VGBS objective (paper §III-B):

    S_sem(N_j)   = cos(q, h_ij)                            (Eq. 8)
    S_total(N_j) = γ · S_sem(N_j) + (1 - γ) · p_j          (Eq. 9)
    Score(path)  = Σ_{t=1}^{|path|} log( S_total(N_t) )    (Eq. 10)

Two practical issues the paper leaves implicit and we resolve here:

1. **Cosine is signed.** Cosine similarity lives in [-1, 1] but Eq. 10 takes ``log(S_total)``. A negative S_total
   makes the log undefined. :func:`to_unit_interval` exposes three rank-preserving strategies to remap the cosine
   into a domain where log is well-defined:

       'shift' : (cos + 1) / 2     — default; preserves rank globally
       'clip'  : max(cos, 0)       — drops anti-aligned mass entirely
       'raw'   : cos               — caller-managed; pair with safe_log

2. **PPR is on an arbitrary scale.** Phase 1 yields the raw stationary distribution π*. :func:`normalize_ppr`
   projects these scores into a comparable scale before interpolation with S_sem. ``"sum"`` (the default) matches
   the paper's "locally normalized probability" description; ``"minmax"`` is a robust alternative when the
   distribution is heavy-tailed.
"""

from __future__ import annotations

from typing import Hashable, Literal

import numpy as np


NodeId = Hashable
CosineUnitStrategy = Literal["shift", "clip", "raw"]
PPRNormMethod      = Literal["sum", "minmax", "none"]


# ── Cosine similarity ────────────────────────────────────────────────────────

def cosine_similarity(q: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Cosine between a single vector ``q`` (D,) and a batch ``H`` (N, D).

    Norms are computed explicitly so callers are not required to pre-normalize. The 1e-12 floor protects against
    zero-vector inputs coming out of degenerate tokenizers.

    Args:
        q (np.ndarray): Query vector of shape (D,).
        H (np.ndarray): Batch of vectors of shape (N, D).

    Returns:
        np.ndarray: Cosine similarity values of shape (N,).
    """
    q = np.asarray(q, dtype=np.float32)
    H = np.asarray(H, dtype=np.float32)
    qn = float(np.linalg.norm(q)) + 1e-12
    Hn = np.linalg.norm(H, axis=1) + 1e-12
    return (H @ q) / (Hn * qn)


# ── Cosine → unit-interval mapping (so log is defined) ───────────────────────

def to_unit_interval(cos: np.ndarray, strategy: CosineUnitStrategy = "shift") -> np.ndarray:
    """Map cosine values into a domain where ``log`` is well-defined.

    All three strategies are rank-preserving for cos ≥ 0, so they do not reorder semantically aligned candidates.
    Differences appear only in how anti-aligned (negative) candidates are treated.

    Args:
        cos (np.ndarray): Cosine similarity values of shape (N,).
        strategy (CosineUnitStrategy, optional): One of ``'shift'``, ``'clip'``, or ``'raw'``.
            Defaults to `"shift"`.

    Returns:
        np.ndarray: Remapped values of shape (N,).
    """
    if strategy == "shift":
        return (cos + 1.0) * 0.5
    if strategy == "clip":
        return np.maximum(cos, 0.0)
    if strategy == "raw":
        return cos
    raise ValueError(f"unknown cosine_unit strategy: {strategy!r}")


# ── PPR normalization (paper: "locally normalized p_j") ──────────────────────

def normalize_ppr(ppr: dict[NodeId, float], method: PPRNormMethod = "sum") -> dict[NodeId, float]:
    """Normalize raw Phase 1 PPR scores into a comparable scale.

    Args:
        ppr (dict[NodeId, float]): Raw PPR scores from Phase 1.
        method (PPRNormMethod, optional): Normalization method. ``'sum'`` normalizes to a probability
            distribution; ``'minmax'`` scales to [0, 1]; ``'none'`` returns the input unchanged.
            Defaults to `"sum"`.

    Returns:
        dict[NodeId, float]: Normalized PPR scores with the same keys as ``ppr``.
    """
    if method == "none" or not ppr:
        return dict(ppr)

    values = np.fromiter(ppr.values(), dtype=np.float64, count=len(ppr))

    if method == "sum":
        total = float(values.sum())
        denom = total if total > 0.0 else 1.0
        return {k: float(v) / denom for k, v in ppr.items()}

    if method == "minmax":
        lo, hi = float(values.min()), float(values.max())
        rng = hi - lo
        if rng <= 0.0:
            return {k: 0.0 for k in ppr}
        return {k: (float(v) - lo) / rng for k, v in ppr.items()}

    raise ValueError(f"unknown PPR normalization method: {method!r}")


# ── Hybrid scoring (Eq. 9) ───────────────────────────────────────────────────

def hybrid_score(sem: np.ndarray, ppr: np.ndarray, gamma: float) -> np.ndarray:
    """Vectorized Eq. 9:   S_total = γ · S_sem + (1 - γ) · p_j.

    γ = 1 reduces VGBS to a pure vector-greedy walk; γ = 0 to a pure PPR-greedy walk. Intermediate values let
    the search trade off semantic alignment against topological centrality.

    Args:
        sem (np.ndarray): Semantic scores of shape (N,).
        ppr (np.ndarray): PPR scores of shape (N,).
        gamma (float): Interpolation weight γ ∈ [0, 1].

    Returns:
        np.ndarray: Hybrid scores of shape (N,).
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}")
    return gamma * sem + (1.0 - gamma) * ppr


# ── Log with floor (Eq. 10) ───────────────────────────────────────────────────

def safe_log(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """log with a floor — keeps Σ log(S_total) finite when S_total → 0 (Eq. 10).

    Args:
        x (np.ndarray): Input values.
        eps (float, optional): Floor value applied before taking the log. Defaults to `1e-12`.

    Returns:
        np.ndarray: log(max(x, eps)).

    Raises:
        ValueError: If ``eps <= 0`` — a non-positive floor would let ``log`` emit
            ``-inf`` (eps == 0) or ``nan`` (eps < 0 with negative ``x``), silently
            corrupting any cumulative score that sums these terms.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")
    return np.log(np.maximum(x, eps))


__all__ = [
    "NodeId",
    "CosineUnitStrategy",
    "PPRNormMethod",
    "cosine_similarity",
    "to_unit_interval",
    "normalize_ppr",
    "hybrid_score",
    "safe_log",
]
