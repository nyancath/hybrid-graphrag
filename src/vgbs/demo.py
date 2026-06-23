"""
Phase 2 / VGBS — Toy Knowledge Graph Demo
=========================================

A self-contained, offline demonstration of the full Vector-Guided
Beam Search pipeline. The graph models a small slice of historical
science where multi-hop reasoning is genuinely required to connect
the query intent to the answer.

Run
---
    uv run python -m src.vgbs.demo
    # or, after pyproject install:
    vgbs-demo
"""

from __future__ import annotations

from ..clients.embedder import HashingBowEmbedder
from ..graph import DictGraphAdapter
from .beam_search import VectorGuidedBeamSearch, VGBSConfig


# ── Toy knowledge graph (mock Phase 1 output) ───────────────────────────────
#
# Designed so that two candidate 2-hop chains start from the seed
# "Marie Curie" and reach the same terminus "Poland":
#
#   (a) Curie  --discovered-->  Polonium  --named_after-->  Poland
#   (b) Curie  --born_in    -->  Warsaw    --capital_of   -->  Poland
#
# With γ ≈ 0.7 and a query about *discovery*, semantic guidance should
# put chain (a) above chain (b) even though PPR may favor neither.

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
}

# Mock Phase 1 PPR scores for C_{k-1} — raw, before local normalization.
PPR: dict[str, float] = {
    "marie_curie":   0.220,    # seed
    "pierre_curie":  0.080,
    "polonium":      0.140,
    "radium":        0.120,
    "warsaw":        0.110,    # competitor on chain (b)
    "poland":        0.100,
    "europe":        0.040,
    "nobel_physics": 0.060,
    "radioactivity": 0.080,
    "uranium":       0.050,
}


# ── Demo entry point ────────────────────────────────────────────────────────

def main() -> None:
    graph = DictGraphAdapter(adjacency=ADJACENCY, node_text=NODE_TEXT, ppr=PPR)

    # Build the embedder vocabulary implicitly via hashing — no model
    # download required. Real research runs should swap in
    # SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5") or similar.
    embedder = HashingBowEmbedder(dim=2048)

    # ── On the choice of `keep_terminal_paths` ─────────────────────────────
    # Eq. 8 of the paper sums log-scores, each of which is negative under any
    # bounded S_total. Shorter paths therefore have higher (less negative)
    # cumulative scores — a well-known length bias of log-probability beam
    # search. The paper does not introduce a length-normalization term, so
    # keeping `keep_terminal_paths=True` (the research-faithful default) lets
    # 1-hop terminals beat 3-hop chains. For the demo we set it to False to
    # constrain every output path to exactly L hops, isolating the effect of
    # vector guidance from path-length effects.
    config = VGBSConfig(
        beam_width=4,
        max_depth=2,
        gamma=0.7,
        cosine_unit="shift",
        ppr_normalization="sum",
        forbid_revisit=True,
        dedup_by_node_sequence=True,
        keep_terminal_paths=False,
    )

    engine = VectorGuidedBeamSearch(embedder=embedder, config=config)

    # Wording chosen so the HashingBowEmbedder (token overlap, no stemming)
    # exhibits a clear semantic signal. With a real sentence encoder
    # (e.g. SentenceTransformerEmbedder), the surface form matters far less.
    query = "Marie Curie discovered element named after country"
    seeds = ["marie_curie"]

    print("=" * 72)
    print(f"Query : {query}")
    print(f"Seeds : {seeds}")
    print(f"Config: B={config.beam_width}  L={config.max_depth}  "
          f"γ={config.gamma}  cosine_unit={config.cosine_unit}")
    print("=" * 72)

    result = engine.run(query=query, seeds=seeds, graph=graph)

    print("\nTop reasoning chains")
    print("-" * 72)
    print(result.render(node_text=NODE_TEXT))

    print("\nPer-hop score decomposition (path #1)")
    print("-" * 72)
    if result.paths:
        for i, hop in enumerate(result.paths[0].hops, start=1):
            print(
                f"  hop {i}: {NODE_TEXT.get(hop.source, hop.source)} "
                f"--{hop.relation}--> {NODE_TEXT.get(hop.target, hop.target)}\n"
                f"          S_sem={hop.sem_score:.4f}  "
                f"p_j={hop.ppr_score:.4f}  "
                f"S_total={hop.hybrid_score:.4f}  "
                f"log(S_total)={hop.log_score:+.4f}"
            )

    print("\nTelemetry")
    print("-" * 72)
    for k, v in result.stats.items():
        print(f"  {k:>20}: {v}")

    # ── γ sweep: illustrate the semantic vs. topological trade-off ──────
    print("\nγ sweep — top-1 chain")
    print("-" * 72)
    for g in (0.0, 0.3, 0.7, 1.0):
        cfg = VGBSConfig(beam_width=4, max_depth=3, gamma=g)
        engine_g = VectorGuidedBeamSearch(embedder=embedder, config=cfg)
        r = engine_g.run(query=query, seeds=seeds, graph=graph)
        top = r.paths[0].render(NODE_TEXT) if r.paths else "<no paths>"
        score = r.paths[0].cumulative_log_score if r.paths else float("nan")
        print(f"  γ={g:.1f}  score={score:+.4f}  {top}")


if __name__ == "__main__":
    main()
