"""
Hybrid GraphRAG — Two-Phase Retrieval Orchestrator
==================================================

A thin, reusable façade over the full retrieval algorithm (paper §III):

    query + seeds
        └─► Phase 1  : Entropy-Aware Personalized PageRank   (src.eappr)
                       → entropy core C_{k-1}
                       → one/m-hop recovery → working subgraph C⁺
                       → global π* restricted to C⁺ (p_j source)
        └─► Phase 2  : Vector-Guided Beam Search             (src.vgbs)
                       walked over C⁺, rooted at the seed set S
                       → top-B explicit reasoning chains

This is the library entry point an experiment loop calls once per question. It
replaces the hand-wired glue previously living inside :mod:`src.demo`.

Design notes
------------
* **Seeds.** The beam is rooted at the *original Phase 1 seed set S* (paper
  §III-B-3: "the global beam is populated with the original Phase 1 query
  seeds S"), not at all of C⁺. C⁺ defines where the walk may *go*, S defines
  where it *starts*.
* **p_j.** Phase 1 hands Phase 2 the raw global π* restricted to C⁺ (via
  :meth:`Phase1Pipeline.to_phase2_adapter`). VGBS re-normalizes it over C⁺
  (``VGBSConfig.ppr_normalization="sum"``, the default), which realizes the
  paper's "locally normalized probability p_j" (Eq. 9).
* **Defaults are paper-faithful.** :class:`Phase1Config` and :class:`VGBSConfig`
  already default to Table II (α=0.85, θ_noise=0.10, τ_sat=0.85, γ=0.7, B=5,
  L=3, m=1), so ``HybridRetriever(embedder)`` reproduces the paper configuration.

Quickstart
----------
    from src.clients.embedder import get_embedder
    from src.graph import DictGraphAdapter
    from src.retriever import HybridRetriever

    retriever = HybridRetriever(embedder=get_embedder())
    result    = retriever.retrieve(query=Q, seeds=S, graph=graph)
    for path in result.paths:
        print(path.render())
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, Iterable

from .clients.embedder import EmbeddingProvider
from .graph import GraphAdapter

from .eappr.pipeline import Phase1Config, Phase1Pipeline, Phase1Result
from .vgbs.beam_search import VGBSConfig, VectorGuidedBeamSearch, VGBSResult
from .vgbs.cache import EmbeddingCache
from .vgbs.path import ReasoningPath, TripletFormatter
from .seeds import SeedRetriever


NodeId = Hashable


# ── Result ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HybridResult:
    """Bundled output of a full two-phase retrieval.

    Attributes:
        query (str): The user question Q.
        phase1 (Phase1Result): Full Phase 1 diagnostics — entropy core C_{k-1},
            recovered bridges, working subgraph C⁺, π*, entropy/mass trace, and
            the cutoff reason. Exposes ``render_subgraph`` / ``render_trace`` /
            ``render_recovery`` for inspection.
        phase2 (VGBSResult): Full Phase 2 result — the top-B reasoning chains and
            beam-search telemetry.
    """

    query: str
    phase1: Phase1Result
    phase2: VGBSResult

    @property
    def paths(self) -> list[ReasoningPath]:
        """The headline output: top-B reasoning chains, best first."""
        return self.phase2.paths

    @property
    def stats(self) -> dict[str, Any]:
        """Merged telemetry from both phases, namespaced by phase."""
        return {
            **{f"phase1.{k}": v for k, v in self.phase1.stats.items()},
            **{f"phase2.{k}": v for k, v in self.phase2.stats.items()},
        }


# ── Orchestrator ─────────────────────────────────────────────────────────────

class HybridRetriever:
    """End-to-end Hybrid GraphRAG retrieval (Phase 1 + Phase 2).

    Stateless across calls aside from the Phase 2 embedding cache, so a single
    instance can be reused across many questions to amortize triplet embeddings.

    Args:
        embedder (EmbeddingProvider): Embedding backend for Phase 2 (and, in real
            runs, the same model that built the graph). For paper parity use
            ``text-embedding-3-small`` via ``src.clients.embedder.get_embedder``.
        phase1_config (Phase1Config, optional): Entropy-Aware PPR hyper-parameters.
            Defaults to Table II values.
        vgbs_config (VGBSConfig, optional): Vector-Guided Beam Search
            hyper-parameters. Defaults to Table II values.
        triplet_formatter (TripletFormatter | None, optional): Overrides how the
            ``[head; relation; tail]`` string is built before embedding. Defaults
            to the natural-language formatter.
        embedding_cache (EmbeddingCache | None, optional): Shared embedding cache.
            Pass one instance to reuse across queries; omit for a fresh cache.
        seed_retriever (SeedRetriever | None, optional): When provided,
            :meth:`retrieve` can derive the seed set S from the query itself
            (call it with ``seeds=None``; paper §III-A-1). Omit to require
            explicit seeds. Defaults to `None`.
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        phase1_config: Phase1Config = Phase1Config(),
        vgbs_config: VGBSConfig = VGBSConfig(),
        triplet_formatter: TripletFormatter | None = None,
        embedding_cache: EmbeddingCache | None = None,
        seed_retriever: SeedRetriever | None = None,
    ) -> None:
        self._phase1 = Phase1Pipeline(config=phase1_config)
        self._vgbs = VectorGuidedBeamSearch(
            embedder=embedder,
            config=vgbs_config,
            triplet_formatter=triplet_formatter,
            embedding_cache=embedding_cache,
        )
        self._seed_retriever = seed_retriever

    def retrieve(
        self,
        query: str,
        seeds: Iterable[NodeId] | None,
        graph: GraphAdapter,
    ) -> HybridResult:
        """Run the full pipeline for one question.

        Args:
            query (str): The user question Q.
            seeds (Iterable[NodeId] | None): Query-aligned seed set S ⊆ V;
                anchors both the Phase 1 teleportation vector and the Phase 2
                beam. Pass ``None`` to derive S from ``query`` via the configured
                ``seed_retriever`` (paper §III-A-1).
            graph (GraphAdapter): Adapter over the *full* graph V. Phase 1 reads
                all of V; Phase 2 receives a view restricted to C⁺ automatically.

        Returns:
            HybridResult: Phase 1 diagnostics + Phase 2 chains + merged telemetry.

        Raises:
            ValueError: if ``seeds`` is ``None`` and no ``seed_retriever`` was
                configured.
        """
        resolved_seeds = self._resolve_seeds(query, seeds, graph)
        p1 = self._phase1.run(graph=graph, seeds=resolved_seeds)
        restricted = Phase1Pipeline.to_phase2_adapter(graph, p1)
        # Walk C⁺ but root the beam at the original seed set S (paper §III-B-3).
        p2 = self._vgbs.run(query=query, seeds=p1.seeds, graph=restricted)
        return HybridResult(query=query, phase1=p1, phase2=p2)

    def _resolve_seeds(
        self,
        query: str,
        seeds: Iterable[NodeId] | None,
        graph: GraphAdapter,
    ) -> Iterable[NodeId]:
        """Return explicit seeds, or derive S from the query (paper §III-A-1)."""
        if seeds is not None:
            return seeds
        if self._seed_retriever is None:
            raise ValueError(
                "seeds=None requires a seed_retriever; pass one to "
                "HybridRetriever(..., seed_retriever=...) or supply seeds "
                "explicitly"
            )
        return self._seed_retriever.retrieve(query, graph).seeds


__all__ = ["HybridResult", "HybridRetriever"]
