"""
Phase 2 / VGBS — Vector-Guided Beam Search
==========================================

Implementation of paper §III-B. Given the Phase 1 outputs

    C_{k-1}   — candidate subgraph
    p_j       — locally normalized PPR over C_{k-1}
    S         — seed nodes

VGBS extracts the top-B explicit reasoning chains of length ≤ L that maximize the cumulative log of the hybrid
transition score:

    S_sem(N_j)   = cos(q, E(T_ij))                         (Eq. 8)
    S_total(N_j) = γ · S_sem(N_j) + (1 - γ) · p_j          (Eq. 9)
    Score(path)  = Σ_{t=1}^{|path|} log( S_total(N_t) )    (Eq. 10)

via a globally pruned beam of width B. Global pruning — pooling every expansion across the entire beam *before*
selecting the top B — is what differentiates VGBS from a per-source greedy walk and is the mechanism by which
"computational resources are dynamically reallocated away from weak initial seed extractions toward the most
mathematically robust reasoning chains" (paper §III-B-3).

Computational considerations
----------------------------
Let N = |C_{k-1}|, d̄ = average out-degree (restricted to C_{k-1}), B = beam width, L = max depth,
D = embedding dimension.

Time complexity per hop
    candidate enumeration       : O(B · d̄)
    triplet construction        : O(B · d̄)
    embedding (cache misses M)  : O(M · D)        ← dominant term
    cosine + hybrid scoring     : O(B · d̄ · D)
    global top-B selection      : O(B · d̄ · log(B · d̄))

Total over L hops              : O(L · B · d̄ · D), bounded independent of N.

Memory
    beam state                  : O(B · L)
    embedding cache             : O(|unique T_ij seen| · D)
    PPR map                     : O(N)

Path-explosion mitigation
    Without pruning the frontier grows as O(d̄^L). VGBS bounds it at B per hop *globally*, not per-seed, which is
    essential when one seed has very different branching factor from another.

Embedding strategy
    All cache-miss triplets of one hop are embedded in a single batch call so model and tokenizer overhead is
    amortized. The cache is content-addressed (SHA-1 of T_ij), so identical triplets — even appearing in different
    beam paths — share one embedding call.

Duplicate-path prevention
    (a) within-path cycles forbidden via O(1) `path.visits(target)`;
    (b) optional dedup of paths that collapse to the same node sequence, keeping the higher-scoring representative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Iterable

import numpy as np

from ..clients.embedder import EmbeddingProvider
from ..graph import EdgeView, GraphAdapter

from .cache import EmbeddingCache
from .path import (
    DefaultTripletFormatter,
    HopRecord,
    ReasoningPath,
    TripletFormatter,
)
from .scoring import (
    CosineUnitStrategy,
    PPRNormMethod,
    cosine_similarity,
    hybrid_score,
    normalize_ppr,
    safe_log,
    to_unit_interval,
)


NodeId = Hashable


# ── Configuration ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class VGBSConfig:
    """Hyper-parameters of Vector-Guided Beam Search.

    Attributes:
        beam_width (int, optional): ``B`` in the paper — paths retained after global pruning at each hop. The
            number of reasoning chains returned by ``run``. Defaults to `5` (paper Table II).
        max_depth (int, optional): ``L`` in the paper — maximum number of edges in any output chain.
            Defaults to `3`.
        gamma (float, optional): ``γ`` in Eq. 9. 1.0 ⇒ pure semantic walk; 0.0 ⇒ pure PPR walk; intermediate
            values balance the two signals. Defaults to `0.7`.
        cosine_unit (str, optional): Strategy for mapping cosine ∈ [-1, 1] into a domain where ``log`` is
            well-defined. One of ``{'shift', 'clip', 'raw'}``. See :func:`scoring.to_unit_interval`.
            Defaults to `"shift"`.
        ppr_normalization (str, optional): How to normalize Phase 1 PPR before interpolation. One of
            ``{'sum', 'minmax', 'none'}``. ``"sum"`` matches the paper's "locally normalized probability".
            Defaults to `"sum"`.
        forbid_revisit (bool, optional): Disallow paths that revisit a node already on the same chain. Standard
            for KGQA beam search; turn off only if cycles are semantically meaningful in your domain.
            Defaults to `True`.
        dedup_by_node_sequence (bool, optional): Collapse paths with identical node sequences (different relation
            choices on a multi-graph) keeping the highest-scoring one. Avoids the beam being dominated by
            parallel-edge twins. Defaults to `True`.
        keep_terminal_paths (bool, optional): Retain paths that can no longer be extended (no in-C_{k-1}
            out-neighbours, or every option is a revisit) so they compete for top-B slots at their current depth.
            Disabling forces every output path to have depth = max_depth. Defaults to `True`. Note that because
            Eq. 10 sums *log* scores (each negative under a bounded S_total), shorter paths accumulate less
            negative mass and naturally outscore longer chains — a length bias inherent to log-probability beam
            search. With the default ``True``, 1-hop terminals can therefore displace 3-hop chains in the final
            top-B; set to ``False`` to isolate vector guidance from path-length effects or to enforce
            uniform-depth output.
        log_eps (float, optional): Floor passed to :func:`scoring.safe_log` so Eq. 10 stays finite when
            S_total → 0. Defaults to `1e-12`.
        min_seed_score (float, optional): Drop seeds whose PPR falls below this fraction of the max PPR in
            C_{k-1}. Useful when Phase 1 hands over many seeds. 0.0 disables filtering. Applied *after*
            normalization. Defaults to `0.0`.
        initial_seed_pruning (bool, optional): If True and |S| > B, the beam is initialized with the B seeds of
            highest normalized PPR rather than all of S. Defaults to `True`.
    """

    beam_width: int = 20
    max_depth: int = 5
    gamma: float = 0.7
    cosine_unit: CosineUnitStrategy = "shift"
    ppr_normalization: PPRNormMethod = "sum"
    forbid_revisit: bool = True
    dedup_by_node_sequence: bool = True
    keep_terminal_paths: bool = True
    log_eps: float = 1e-12
    min_seed_score: float = 0.0
    initial_seed_pruning: bool = True

    def __post_init__(self) -> None:
        """Fail fast on configurations that would otherwise produce silently wrong results.

        ``beam_width < 1`` empties the beam after the first hop; ``max_depth < 1`` skips the search loop
        entirely; ``log_eps <= 0`` lets :func:`scoring.safe_log` emit ``-inf``/``nan``; ``gamma`` and
        ``min_seed_score`` outside their valid ranges distort scoring without warning.
        """
        if self.beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {self.beam_width}")
        if self.max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {self.max_depth}")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma}")
        if self.log_eps <= 0.0:
            raise ValueError(f"log_eps must be > 0, got {self.log_eps}")
        if self.min_seed_score < 0.0:
            raise ValueError(f"min_seed_score must be >= 0, got {self.min_seed_score}")


# ── Result ───────────────────────────────────────────────────────────────────

@dataclass
class VGBSResult:
    """Output of :meth:`VectorGuidedBeamSearch.run`.

    Attributes:
        query (str): The user question Q.
        paths (list[ReasoningPath]): Top-B chains, sorted descending by cumulative log score.
        stats (dict[str, float], optional): Telemetry — hops executed, candidate count, embedding calls vs.
            cache hits, etc. Useful for benchmarking. Defaults to `{}`.
    """

    query: str
    paths: list[ReasoningPath]
    stats: dict[str, float] = field(default_factory=dict)

    def render(self, node_text: dict[NodeId, str] | None = None) -> str:
        """Pretty-print all paths for log / report inspection."""
        if not self.paths:
            return "<no reasoning paths>"
        lines: list[str] = []
        for i, p in enumerate(self.paths, start=1):
            lines.append(
                f"[{i:>2}] score={p.cumulative_log_score:+.4f}  depth={p.depth}\n"
                f"     {p.render(node_text)}"
            )
        return "\n".join(lines)


# ── Algorithm ────────────────────────────────────────────────────────────────

class VectorGuidedBeamSearch:
    """Phase 2 of Hybrid GraphRAG (paper §III-B).

    The class is stateless across runs aside from the embedding cache. To share an embedding cache across multiple
    queries, pass the same ``EmbeddingCache`` instance into the constructor of one engine and re-use that engine.
    To benchmark cache effects, instantiate a fresh cache per run.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        config: VGBSConfig = VGBSConfig(),
        *,
        triplet_formatter: TripletFormatter | None = None,
        embedding_cache: EmbeddingCache | None = None,
    ) -> None:
        self.embedder = embedder
        self.config = config
        self.formatter: TripletFormatter = triplet_formatter or DefaultTripletFormatter()
        self.cache = embedding_cache if embedding_cache is not None else EmbeddingCache()

    # ── Entry point ──────────────────────────────────────────────────────────

    def run(
        self,
        query: str,
        seeds: Iterable[NodeId],
        graph: GraphAdapter,
    ) -> VGBSResult:
        """Execute VGBS over ``graph`` rooted at ``seeds`` for ``query``.

        Args:
            query (str): The user question Q. Embedded once via ``embedder.embed``.
            seeds (Iterable[NodeId]): Phase 1 seed nodes S ⊆ C_{k-1}. Seeds outside the adapter's reported
                ``nodes()`` are silently dropped.
            graph (GraphAdapter): Any object implementing the :class:`GraphAdapter` Protocol. The algorithm
                explores only nodes reported by ``graph.contains_node`` — i.e., C_{k-1}.

        Returns:
            VGBSResult: Up to B paths sorted by descending cumulative log score (Eq. 10).
        """
        cfg = self.config

        # ─── §III-B-1: Semantic initialization ────────────────────────────
        # q = E(Q). Embedded once; reused for every hop's cosine.
        q_vec = self.embedder.embed([query])[0]

        # Locally normalize PPR over C_{k-1} so that p_j is on a scale
        # comparable to S_sem (after cosine_unit mapping).
        ppr_raw = {n: graph.get_ppr_score(n) for n in graph.nodes()}
        ppr = normalize_ppr(ppr_raw, method=cfg.ppr_normalization)

        # ─── Beam initialization at t = 0 ──────────────────────────────────
        # Dedupe input order while preserving stability. Drop seeds not in
        # C_{k-1} (defensive — Phase 1 should already guarantee this).
        ordered_seeds = list(dict.fromkeys(seeds))
        valid_seeds = [s for s in ordered_seeds if graph.contains_node(s)]

        # Optional: drop weak seeds and cap |S| to B for the initial beam.
        if cfg.min_seed_score > 0.0 and ppr:
            ppr_max = max(ppr.values())
            thresh = cfg.min_seed_score * ppr_max
            valid_seeds = [s for s in valid_seeds if ppr.get(s, 0.0) >= thresh]
        if cfg.initial_seed_pruning and len(valid_seeds) > cfg.beam_width:
            # Secondary key (node-id string) makes the top-B seed cut reproducible on PPR ties.
            valid_seeds.sort(key=lambda n: (ppr.get(n, 0.0), str(n)), reverse=True)
            valid_seeds = valid_seeds[: cfg.beam_width]

        beam: list[ReasoningPath] = [ReasoningPath.from_seed(s) for s in valid_seeds]
        if not beam:
            return VGBSResult(query=query, paths=[], stats={"seeds_used": 0.0})

        terminal: list[ReasoningPath] = []
        stats: dict[str, float] = {
            "seeds_used": float(len(beam)),
            "hops_executed": 0.0,
            "total_candidates": 0.0,
            "embedding_calls": 0.0,
            "cache_hits": 0.0,
        }

        # ─── §III-B-3: Global beam search loop ────────────────────────────
        for hop_idx in range(1, cfg.max_depth + 1):

            # 1. Enumerate (path, edge) expansions across the entire beam.
            #    This is the "expand all active paths" step.
            expansions: list[tuple[ReasoningPath, EdgeView]] = []
            for path in beam:
                for edge in graph.get_neighbors(path.last_node):
                    if cfg.forbid_revisit and path.visits(edge.target):
                        continue
                    expansions.append((path, edge))
            stats["total_candidates"] += float(len(expansions))

            # 2. Paths that produced no valid expansion are terminal —
            #    record them so they can still compete for output slots
            #    at their current depth.
            extending_ids = {id(p) for p, _ in expansions}
            if cfg.keep_terminal_paths:
                for p in beam:
                    if id(p) not in extending_ids:
                        terminal.append(p)

            if not expansions:
                break

            # 3. Build T_ij for every candidate expansion.
            triplets = [
                self.formatter(
                    graph.get_node_text(p.last_node),
                    graph.get_edge_text(e),
                    graph.get_node_text(e.target),
                )
                for p, e in expansions
            ]

            # 4. Batched, cache-aware embedding: h_ij = E(T_ij).
            h_matrix, n_calls, n_hits = self._embed_batched(triplets)
            stats["embedding_calls"] += float(n_calls)
            stats["cache_hits"] += float(n_hits)

            # 5. Hybrid scoring.
            sem_raw  = cosine_similarity(q_vec, h_matrix)              # Eq. 8
            sem      = to_unit_interval(sem_raw, cfg.cosine_unit)
            ppr_tgt  = np.fromiter(
                (ppr.get(e.target, 0.0) for _, e in expansions),
                dtype=np.float32,
                count=len(expansions),
            )
            s_total  = hybrid_score(sem, ppr_tgt, cfg.gamma)           # Eq. 9
            log_step = safe_log(s_total, cfg.log_eps)                  # Eq. 10 term

            # 6. Build extended ReasoningPaths.
            extended: list[ReasoningPath] = []
            for (path, edge), s_v, p_v, st_v, ls_v in zip(
                expansions,
                sem.tolist(),
                ppr_tgt.tolist(),
                s_total.tolist(),
                log_step.tolist(),
            ):
                hop = HopRecord(
                    source=path.last_node,
                    target=edge.target,
                    relation=edge.relation,
                    sem_score=float(s_v),
                    ppr_score=float(p_v),
                    hybrid_score=float(st_v),
                    log_score=float(ls_v),
                )
                extended.append(path.extend(hop))

            # 7. Global pruning: pool all expansions, sort by cumulative
            #    log-score, keep top-B. This is the heart of VGBS — a
            #    weak seed yields paths that lose the global competition
            #    against strong-seed paths, freeing slots for the latter.
            extended.sort(key=_sort_key, reverse=True)
            if cfg.dedup_by_node_sequence:
                extended = _dedup_paths_keep_best(extended)
            beam = extended[: cfg.beam_width]
            stats["hops_executed"] = float(hop_idx)

        # ─── Final emission ───────────────────────────────────────────────
        # Merge surviving beam with terminated paths, dedup, take top-B.
        all_paths = beam + terminal if cfg.keep_terminal_paths else beam
        all_paths.sort(key=_sort_key, reverse=True)
        if cfg.dedup_by_node_sequence:
            all_paths = _dedup_paths_keep_best(all_paths)
        top = all_paths[: cfg.beam_width]

        stats["final_paths"] = float(len(top))
        stats["cache_size"]  = float(len(self.cache))
        return VGBSResult(query=query, paths=top, stats=stats)

    # ── Internals ────────────────────────────────────────────────────────────

    def _embed_batched(self, texts: list[str]) -> tuple[np.ndarray, int, int]:
        """Embed ``texts`` using the cache + a single batched encode call.

        Pure with respect to telemetry: counts are returned rather than written into a shared dict, leaving
        accumulation to the caller (immutability over in-place mutation).

        Args:
            texts (list[str]): Triplet strings to embed.

        Returns:
            tuple[np.ndarray, int, int]: ``(embeddings, embedding_calls, cache_hits)`` — ``embeddings`` is an
                (N, dim) float32 array aligned with ``texts``; ``embedding_calls`` is the number of cache
                misses sent to the embedder; ``cache_hits`` is the number served from cache.
        """
        out = np.empty((len(texts), self.embedder.dim), dtype=np.float32)
        miss_idx: list[int] = []
        miss_txt: list[str] = []
        cache_hits = 0

        for i, t in enumerate(texts):
            v = self.cache.get(t)
            if v is None:
                miss_idx.append(i)
                miss_txt.append(t)
            else:
                out[i] = v
                cache_hits += 1

        if miss_txt:
            new_vecs = self.embedder.embed(miss_txt)
            for i, t, v in zip(miss_idx, miss_txt, new_vecs):
                out[i] = v
                self.cache.put(t, v)

        return out, len(miss_txt), cache_hits


# ── Helpers ──────────────────────────────────────────────────────────────────

def _sort_key(path: ReasoningPath) -> tuple[float, tuple[str, ...]]:
    """Deterministic ordering key for the global beam.

    Primary: cumulative log score (Eq. 10). Secondary: the node-id sequence projected to strings, which breaks
    score ties reproducibly across runs and graph backends *regardless* of ``get_neighbors`` iteration order —
    important for ablation reproducibility. Strings are used so heterogeneous / non-comparable node ids never
    raise ``TypeError`` during the sort.
    """
    return (path.cumulative_log_score, tuple(str(n) for n in path.nodes))


def _dedup_paths_keep_best(paths: list[ReasoningPath]) -> list[ReasoningPath]:
    """Collapse paths sharing a node sequence; keep the first occurrence.

    Assumes ``paths`` is already sorted descending by cumulative score. Python dict preserves insertion order, so
    the returned list is in the same descending order with duplicates removed.

    Args:
        paths (list[ReasoningPath]): Pre-sorted list of reasoning paths.

    Returns:
        list[ReasoningPath]: Deduplicated list preserving the best (first) path per node sequence.
    """
    seen: dict[tuple[NodeId, ...], ReasoningPath] = {}
    for p in paths:
        seen.setdefault(p.nodes, p)
    return list(seen.values())


__all__ = [
    "VGBSConfig",
    "VGBSResult",
    "VectorGuidedBeamSearch",
]
