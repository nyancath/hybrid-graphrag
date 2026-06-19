"""
Seed-Node Retrieval (paper §III-A-1)
====================================

The stage that turns a query into the seed set S feeding Phase 1:

    relevance_scores / select_top_seeds    — pure Eq. 1 kernels (offline)
    SeedRetriever, SeedConfig, SeedResult  — LLM + embedder orchestration
"""

from .retriever import (
    DEFAULT_NUM_SEEDS,
    KeywordExtractor,
    SeedConfig,
    SeedResult,
    SeedRetriever,
)
from .scoring import relevance_scores, select_top_seeds

__all__ = [
    "DEFAULT_NUM_SEEDS",
    "KeywordExtractor",
    "SeedConfig",
    "SeedResult",
    "SeedRetriever",
    "relevance_scores",
    "select_top_seeds",
]
