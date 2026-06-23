"""
Phase 1 / Seed-Node Retrieval Demo
==================================

A self-contained, offline demonstration of the seed-node retrieval step.
This script demonstrates how a query is turned into a set of keywords,
which are embedded and matched against the entire graph (Eq. 1 of the paper)
to select the top-|S| starting points (seed nodes) for the next phases.

Run
---
    uv run python -m src.seeds.demo
"""

from __future__ import annotations

from ..clients.embedder import HashingBowEmbedder
from ..graph import DictGraphAdapter
from .retriever import SeedConfig, SeedRetriever


# ── Toy knowledge graph ──────────────────────────────────────────────────────
#
# Same graph as EAPPR and VGBS demos for consistency.

NODE_TEXT: dict[str, str] = {
    "marie_curie":   "Marie Curie",
    "pierre_curie":  "Pierre Curie",
    "polonium":      "Polonium",
    "radium":        "Radium",
    "warsaw":        "Warsaw",
    "poland":        "Poland",
    "europe":        "Europe",
    "nobel_physics": "Nobel Prize in Physics",
    "radioactivity": "Radioactivity",
    "uranium":       "Uranium",
    "albert_einstein": "Albert Einstein",
    "relativity":    "Theory of Relativity",
}

# (source, target, relation, edge_id)
ADJACENCY: dict[str, list[tuple[str, str, str | None]]] = {
    "marie_curie": [
        ("polonium",      "discovered",     None),
        ("radium",        "discovered",     None),
        ("warsaw",        "born in",        None),
        ("nobel_physics", "won",            None),
        ("radioactivity", "researched",     None),
        ("pierre_curie",  "married to",     None),
    ],
    "pierre_curie": [
        ("marie_curie",   "married to",     None),
        ("nobel_physics", "won",            None),
        ("radioactivity", "researched",     None),
    ],
    "polonium": [
        ("poland",        "named after",    None),
        ("radioactivity", "exhibits",       None),
        ("marie_curie",   "discovered by",  None),
    ],
    "radium": [
        ("radioactivity", "exhibits",       None),
        ("marie_curie",   "discovered by",  None),
        ("uranium",       "decay product of", None),
    ],
    "warsaw": [
        ("poland",        "capital of",     None),
    ],
    "poland": [
        ("europe",        "located in",     None),
        ("warsaw",        "has capital",    None),
    ],
    "radioactivity": [
        ("uranium",       "exhibited by",   None),
    ],
    "nobel_physics": [],
    "europe": [],
    "uranium": [
        ("radioactivity", "exhibits",       None),
    ],
    "albert_einstein": [
        ("relativity",    "developed",      None),
    ],
    "relativity": [],
}


# ── Demo entry point ────────────────────────────────────────────────────────

def main() -> None:
    # 1. Initialize the toy graph
    graph = DictGraphAdapter(adjacency=ADJACENCY, node_text=NODE_TEXT)

    # 2. Use a local HashingBowEmbedder (no network / OpenAI required for the demo)
    embedder = HashingBowEmbedder(dim=2048)

    # 3. Inject a stub keyword extractor so we don't hit the real LLM in the demo.
    # In production, SeedRetriever defaults to the OpenAI LLM-based extractor.
    def mock_extract_keywords(query: str) -> list[str]:
        # A hardcoded mock response simulating what the LLM would output
        return ["Marie Curie", "element", "country"]

    # 4. Configure and initialize the retriever
    config = SeedConfig(num_seeds=3, min_score=-1.0)
    retriever = SeedRetriever(
        embedder=embedder,
        extract_keywords=mock_extract_keywords,
        config=config,
    )

    query = "Marie Curie discovered element named after country"

    print("=" * 78)
    print("Phase 1 — Seed-Node Retrieval Demo")
    print(f"  Query    : {query}")
    print(f"  Config   : |S|={config.num_seeds}  min_score={config.min_score}")
    print(f"  |V|      : {len(NODE_TEXT)} candidate nodes")
    print("=" * 78)

    # 5. Run the retrieval
    result = retriever.retrieve(query=query, graph=graph)

    print("\n1. Query Keyword Extraction (Mocked LLM Step)")
    print("-" * 78)
    print(f"  Extracted Keywords K: {result.keywords}")

    print("\n2. Node Scoring & Top-|S| Selection (Eq. 1)")
    print("-" * 78)
    if not result.seeds:
        print("  No seeds found.")
    else:
        for i, seed_id in enumerate(result.seeds, start=1):
            score = result.scores[seed_id]
            text = NODE_TEXT.get(str(seed_id), str(seed_id))
            print(f"  {i}. [score={score:+.4f}]  {seed_id:15s} : {text}")

    # ── Ablation: Changing the keywords ──────────────────────────────────────
    print("\n3. Ablation: What if the LLM extracted different keywords?")
    print("-" * 78)
    
    def alternate_extract(query: str) -> list[str]:
        # Simulating a completely different query focus
        return ["Nobel Prize in Physics", "Albert Einstein"]
        
    retriever_alt = SeedRetriever(
        embedder=embedder,
        extract_keywords=alternate_extract,
        config=SeedConfig(num_seeds=3)
    )
    result_alt = retriever_alt.retrieve(query="What did Einstein win?", graph=graph)
    
    print(f"  Extracted Keywords K: {result_alt.keywords}")
    for i, seed_id in enumerate(result_alt.seeds, start=1):
        score = result_alt.scores[seed_id]
        text = NODE_TEXT.get(str(seed_id), str(seed_id))
        print(f"  {i}. [score={score:+.4f}]  {seed_id:15s} : {text}")


if __name__ == "__main__":
    main()
