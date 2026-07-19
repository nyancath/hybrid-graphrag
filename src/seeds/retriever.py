"""
Seed-Node Retrieval — Orchestrator (paper §III-A-1)
===================================================

Turns a natural-language question Q into the seed set S that anchors the whole
pipeline::

    Q                     ──LLM──▶   keywords K
    K, nodes(graph)       ──embed──▶ vectors
    vectors               ──Eq. 1──▶ rel(n) = max_k cos(E(k), E(n))
    rel(n)                ──top-|S|─▶ seed set S

The LLM keyword step is injectable so the scorer can be exercised fully offline
(pass a stub ``extract_keywords`` + a toy embedder). The default extractor wires
:func:`src.extraction.query_keyword_extractor.extract_query_keywords` to the
project's OpenAI-compatible client.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Hashable

import numpy as np

from src.clients.embedder import EmbeddingProvider
from src.graph import GraphAdapter
from src.logger import get_logger

from .scoring import keyword_node_cosines, select_seeds_round_robin

logger = get_logger(__name__)

NodeId = Hashable
KeywordExtractor = Callable[[str], list[str]]

# |S| upper bound. Configurable — the paper's Table II
DEFAULT_NUM_SEEDS = 5

# How many graph nodes a single keyword may anchor. |S| is the *cap*, not a quota: filling
# five slots from two keywords means padding with each keyword's 2nd- and 3rd-best cosine
# match, which on an OpenIE graph are degree-1 fragments ("the period in Ed Wood's life") or
# outright strangers. Every junk seed still takes 1/|S| of the teleport mass, so PPR starts
# the walk mostly on noise and C⁺ blows up. One precise anchor per keyword is what multi-hop
# actually needs — raise this only if seeds turn out to be under-covering.
DEFAULT_SEEDS_PER_KEYWORD = 1


# ── Config / result ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class SeedConfig:
    """Seed-retrieval hyper-parameters.

    Attributes:
        num_seeds (int): |S|, how many seeds to return. Defaults to `DEFAULT_NUM_SEEDS`.
        min_score (float): cosine relevance floor; nodes below it are never seeded. Defaults to 0.0.
    """

    num_seeds: int = DEFAULT_NUM_SEEDS
    min_score: float = 0.0
    seeds_per_keyword: int = DEFAULT_SEEDS_PER_KEYWORD

    def __post_init__(self) -> None:
        if self.num_seeds < 1:
            raise ValueError(f"num_seeds must be >= 1, got {self.num_seeds}")
        if not -1.0 <= self.min_score <= 1.0:
            raise ValueError(f"min_score must be in [-1, 1], got {self.min_score}")
        if self.seeds_per_keyword < 1:
            raise ValueError(
                f"seeds_per_keyword must be >= 1, got {self.seeds_per_keyword}"
            )


@dataclass(frozen=True)
class SeedResult:
    """Output of seed retrieval.

    Attributes:
        query (str): the question Q.
        keywords (tuple[str, ...]): extracted key entities K (after fallback, if extraction returned    nothing).
        seeds (tuple[NodeId, ...]): the selected seed node ids S, best first.
        scores (dict[NodeId, float]): relevance score (Eq. 1) per selected seed.
    """

    query: str
    keywords: tuple[str, ...]
    seeds: tuple[NodeId, ...]
    scores: dict[NodeId, float] = field(default_factory=dict)


# ── Orchestrator ─────────────────────────────────────────────────────────────

class SeedRetriever:
    """Derives the Phase 1 seed set S from a query (paper §III-A-1)."""

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        extract_keywords: KeywordExtractor | None = None,
        config: SeedConfig = SeedConfig(),
    ) -> None:
        """Initialize the SeedRetriever.

        Args:
            embedder (EmbeddingProvider): embedding backend; must be the same model
                used to build the graph so keyword/node cosines are comparable.
            config (SeedConfig, optional): |S| and the relevance floor. Defaults to
                ``SeedConfig()``.
            extract_keywords (KeywordExtractor | None, optional): override for the
                query→keywords step. `None` builds the default LLM-backed extractor
                from project settings. Inject a stub for offline use. Defaults to
                `None`.
        """
        self._embedder = embedder
        self._config = config
        self._extract_keywords = extract_keywords or _build_default_extractor()

    def retrieve(self, query: str, graph: GraphAdapter) -> SeedResult:
        """Score every graph node against the query keywords and take top-|S|.

        Args:
            query (str): the natural-language question Q (non-empty).
            graph (GraphAdapter): adapter over the full graph V whose nodes are
                the seed candidates.

        Returns:
            SeedResult: keywords, the selected seed set S, and per-seed scores.

        Raises:
            ValueError: if ``query`` is empty or whitespace.
        """
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")

        keywords = self._resolve_keywords(query)
        node_ids = list(graph.nodes())
        if not node_ids:
            logger.warning("[seeds] graph has no nodes; returning empty seed set")
            return SeedResult(query=query, keywords=tuple(keywords), seeds=())

        keyword_vecs = self._embedder.embed(keywords)

        # Build node_vecs, preferring pre-computed embeddings from the graph
        node_vecs_list = []
        missing_texts = []
        missing_indices = []

        for i, n in enumerate(node_ids):
            emb = graph.get_node_embedding(n)
            if emb is not None:
                node_vecs_list.append(emb)
            else:
                node_vecs_list.append(None)
                missing_texts.append(graph.get_node_text(n))
                missing_indices.append(i)

        if missing_texts:
            logger.info(f"[seeds] Embedding {len(missing_texts)} missing nodes on the fly")
            computed_vecs = self._embedder.embed(missing_texts)
            for idx, vec in zip(missing_indices, computed_vecs):
                node_vecs_list[idx] = vec
        
        node_vecs = np.vstack(node_vecs_list)

        cos = keyword_node_cosines(keyword_vecs, node_vecs)   # (K, N)
        budget = min(
            self._config.num_seeds,
            self._config.seeds_per_keyword * len(keywords),
        )
        seeds = select_seeds_round_robin(
            node_ids, cos, num_seeds=budget, min_score=self._config.min_score,
        )
        # Reported score stays Eq. 1 (max over keywords) regardless of how the seed was picked.
        scores = cos.max(axis=0) if cos.shape[0] else np.zeros(len(node_ids), dtype=np.float32)
        score_by_id = {nid: float(s) for nid, s in zip(node_ids, scores)}
        return SeedResult(
            query=query,
            keywords=tuple(keywords),
            seeds=tuple(seeds),
            scores={nid: score_by_id[nid] for nid in seeds},
        )

    def _resolve_keywords(self, query: str) -> list[str]:
        """Extract keywords, falling back to the raw query when none are found.
        
        Args:
            query (str): The natural-language question Q.
            
        Returns:
            list[str]: A list of extracted keywords. If the extractor yields 
                nothing, returns a single-element list containing the raw query.
        """
        keywords = self._extract_keywords(query)
        if not keywords:
            logger.warning(
                "[seeds] no keywords extracted; falling back to the raw query"
            )
            return [query.strip()]
        return keywords


def _build_default_extractor() -> KeywordExtractor:
    """Bind the project LLM client to the query keyword extractor.

    Imports are deferred so offline callers that inject ``extract_keywords``
    never construct an OpenAI client.

    Returns:
        KeywordExtractor: a ``query -> list[str]`` callable.
    """
    from src.clients.llm import get_openai_client
    from src.extraction.query_keyword_extractor import extract_query_keywords

    client = get_openai_client()
    return lambda query: extract_query_keywords(query, client)


__all__ = [
    "NodeId",
    "KeywordExtractor",
    "DEFAULT_NUM_SEEDS",
    "SeedConfig",
    "SeedResult",
    "SeedRetriever",
]
