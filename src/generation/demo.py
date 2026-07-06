"""
Downstream Answer Generation — Offline Demo
===========================================

Self-contained, offline demonstration of the answer-generation stage (paper
§III-C). It runs the full two-phase retrieval over the same toy knowledge graph
used by :mod:`src.demo`, then feeds the resulting reasoning paths to
:func:`src.generation.generate_answer`.

To stay fully offline (no network / LLM endpoint), the chat client is stubbed. 
This exercises path serialization and JSON parsing without a real model call.

Run
---
    uv run answer-gen-demo
    # or: uv run python -m src.generation.demo
"""

from __future__ import annotations

from dataclasses import dataclass

from ..clients.embedder import HashingBowEmbedder
from ..graph import DictGraphAdapter
from ..eappr.pipeline import Phase1Config
from ..vgbs.beam_search import VGBSConfig
from ..retriever import HybridRetriever
from ..demo import ADJACENCY, NODE_TEXT
from .answer_generator import generate_answer


# ── Stub chat client (keeps the demo offline) ────────────────────────────────
#
# generate_answer only touches ``client.chat.completions.create(...).choices[0]
# .message.content``. We reproduce just that shape and return a canned JSON
# answer, so no LLM endpoint is required.

@dataclass
class _StubMessage:
    content: str


@dataclass
class _StubChoice:
    message: _StubMessage


@dataclass
class _StubResponse:
    choices: list[_StubChoice]


class _StubCompletions:
    def __init__(self, canned: str):
        self._canned = canned

    def create(self, **_kwargs) -> _StubResponse:
        return _StubResponse(choices=[_StubChoice(message=_StubMessage(self._canned))])


class _StubChat:
    def __init__(self, canned: str):
        self.completions = _StubCompletions(canned)


class StubClient:
    """Minimal stand-in for an OpenAI client that returns a fixed JSON answer."""

    def __init__(self, canned: str):
        self.chat = _StubChat(canned)


# ── Demo entry point ─────────────────────────────────────────────────────────

def main() -> None:
    graph_full = DictGraphAdapter(adjacency=ADJACENCY, node_text=NODE_TEXT)
    seeds = ["marie_curie", "element", "country"]
    query = "Marie Curie discovered element named after country"

    print("=" * 78)
    print("Downstream Answer Generation — Offline Demo")
    print(f"  Query : {query}")
    print(f"  Seeds : {seeds}")
    print("=" * 78)

    # Paper Table II defaults, tuned for the toy graph (same as src.demo).
    phase1_cfg = Phase1Config(
        alpha=0.85,
        convergence_eps=1e-6,
        max_iterations=200,
        theta_noise=1.00,
        tau_sat=0.90,
        min_subgraph_size=5,
    )
    vgbs_cfg = VGBSConfig(
        beam_width=4,
        max_depth=2,
        gamma=0.7,
        cosine_unit="shift",
        ppr_normalization="none",
        forbid_revisit=True,
        dedup_by_node_sequence=True,
        keep_terminal_paths=False,
    )

    retriever = HybridRetriever(
        embedder=HashingBowEmbedder(dim=2048),
        phase1_config=phase1_cfg,
        vgbs_config=vgbs_cfg,
    )
    result = retriever.retrieve(query=query, seeds=seeds, graph=graph_full)

    print("\nRetrieved reasoning paths (Phase 2 output)")
    print("-" * 78)
    if result.paths:
        for i, path in enumerate(result.paths, start=1):
            print(f"  {i}. {path.render(node_text=NODE_TEXT)}")
    else:
        print("  (none)")

    # Stubbed generator — canned JSON simulating what the LLM would return.
    stub = StubClient('{"answer": "Poland", "rationale": '
                      '"Marie Curie discovered polonium, which is named after Poland."}')
    answer = generate_answer(query, result, node_text=NODE_TEXT, client=stub)

    print("\nGenerated answer (stubbed LLM)")
    print("-" * 78)
    print(f"  answer    : {answer.answer}")
    print(f"  rationale : {answer.rationale}")
    print(f"  grounded on {len(answer.paths_rendered)} path(s)")

    # Demonstrate the empty-paths fallback branch (no LLM call).
    print("\nFallback when no paths are retrieved")
    print("-" * 78)

    @dataclass(frozen=True)
    class _EmptyResult:
        paths: list = None

        def __post_init__(self):
            object.__setattr__(self, "paths", [])

    empty = generate_answer(query, _EmptyResult(), node_text=NODE_TEXT, client=stub)
    print(f"  answer    : {empty.answer}")
    print(f"  rationale : {empty.rationale}")


if __name__ == "__main__":
    main()
