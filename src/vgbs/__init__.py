"""
Phase 2 of Hybrid GraphRAG — Local Walking via Vector-Guided Beam Search
========================================================================

Public API. Import either from the package root or from individual
modules; both work.

Cross-cutting infrastructure lives outside this package:
  * :mod:`src.graph`            — graph adapter Protocol and reference adapters
                                  (shared with Phase 1, see :mod:`src.eappr`)
  * :mod:`src.clients.embedder` — embedding Protocol and concrete backends
                                  (shared with :mod:`src.build_graph`)

Quickstart
----------
    from src.clients.embedder import HashingBowEmbedder
    from src.graph import DictGraphAdapter
    from src.vgbs import VGBSConfig, VectorGuidedBeamSearch

    graph    = DictGraphAdapter(adjacency=..., node_text=..., ppr=...)
    embedder = HashingBowEmbedder(dim=1024)
    engine   = VectorGuidedBeamSearch(
        embedder=embedder,
        config=VGBSConfig(beam_width=5, max_depth=3, gamma=0.7),
    )
    result   = engine.run(query=..., seeds=[...], graph=graph)
"""

from .beam_search import VectorGuidedBeamSearch, VGBSConfig, VGBSResult
from .cache import EmbeddingCache
from .path import (
    BracketedTripletFormatter,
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


__all__ = [
    # path
    "HopRecord",
    "ReasoningPath",
    "TripletFormatter",
    "DefaultTripletFormatter",
    "BracketedTripletFormatter",
    # scoring
    "CosineUnitStrategy",
    "PPRNormMethod",
    "cosine_similarity",
    "to_unit_interval",
    "normalize_ppr",
    "hybrid_score",
    "safe_log",
    # cache
    "EmbeddingCache",
    # main algorithm
    "VGBSConfig",
    "VGBSResult",
    "VectorGuidedBeamSearch",
]
