"""
Hybrid GraphRAG — End-to-End Phase 1 + Phase 2 Demo
====================================================

A self-contained, offline run of the full two-phase retrieval pipeline:

    user query   ──►  Phase 1 (Entropy-Aware PPR)  ──►  C_{k-1}, p_j, S
                                                                │
                                                                ▼
                                Phase 2 (Vector-Guided Beam Search)
                                                                │
                                                                ▼
                                top-B explicit reasoning chains

The toy knowledge graph extends the Phase-2-only demo with a peripheral cluster (Einstein → relativity → black
holes → Hawking → …) that is *weakly* reachable from the seed "Marie Curie". This gives the entropy-aware cutoff
something real to do: it must recognize that mass has drained out of the relevant Curie cluster into the noisy
tail and stop growing C_k before those peripherals contaminate the beam.

Run
---
    uv run python -m src.demo
"""

from __future__ import annotations

from .clients.embedder import HashingBowEmbedder
from .graph import DictGraphAdapter
from .vgbs.beam_search import VGBSConfig

from .eappr.pipeline import Phase1Config
from .retriever import HybridRetriever


# ── Extended toy knowledge graph (20 nodes) ─────────────────────────────────

NODE_TEXT: dict[str, str] = {
    # Core Curie cluster (relevant to the query)
    "marie_curie":          "Marie Curie",
    "pierre_curie":         "Pierre Curie",
    "polonium":             "Polonium",
    "radium":               "Radium",
    "warsaw":               "Warsaw",
    "poland":               "Poland",
    "europe":               "Europe",
    "nobel_physics":        "Nobel Prize in Physics",
    "radioactivity":        "Radioactivity",
    "uranium":              "Uranium",
    # Peripheral cluster (distantly connected, mostly noise for this query)
    "albert_einstein":      "Albert Einstein",
    "relativity":           "Theory of Relativity",
    "speed_of_light":       "Speed of Light",
    "black_holes":          "Black Holes",
    "stephen_hawking":      "Stephen Hawking",
    "brief_history":        "A Brief History of Time",
    "cambridge":            "Cambridge University",
    "ernest_rutherford":    "Ernest Rutherford",
    "gold_foil_experiment": "Gold Foil Experiment",
    "atom":                 "Atom",
}

ADJACENCY: dict[str, list[tuple[str, str, str | None]]] = {
    # ─── Core Curie cluster ────────────────────────────────────────────────
    "marie_curie": [
        ("polonium",         "discovered",       None),
        ("radium",           "discovered",       None),
        ("warsaw",           "born in",          None),
        ("nobel_physics",    "won",              None),
        ("radioactivity",    "researched",       None),
        ("pierre_curie",     "married to",       None),
    ],
    "pierre_curie": [
        ("marie_curie",      "married to",       None),
        ("nobel_physics",    "won",              None),
        ("radioactivity",    "researched",       None),
        ("albert_einstein",  "contemporary of",  None),     # bridge to noise
    ],
    "polonium": [
        ("poland",           "named after",      None),
        ("radioactivity",    "exhibits",         None),
        ("marie_curie",      "discovered by",    None),
    ],
    "radium": [
        ("radioactivity",    "exhibits",         None),
        ("marie_curie",      "discovered by",    None),
        ("uranium",          "decay product of", None),
    ],
    "warsaw":    [("poland",   "capital of",    None)],
    "poland":    [
        ("europe",    "located in",  None),
        ("warsaw",    "has capital", None),
    ],
    "radioactivity": [
        ("uranium",          "exhibited by",   None),
        ("ernest_rutherford","studied by",     None),
    ],
    "nobel_physics": [],
    "europe":        [],
    "uranium":       [("radioactivity", "exhibits", None)],

    # ─── Peripheral / noise cluster ────────────────────────────────────────
    "albert_einstein": [
        ("relativity",       "developed",   None),
        ("nobel_physics",    "won",         None),
    ],
    "relativity": [
        ("speed_of_light",   "involves",    None),
        ("black_holes",      "applies to",  None),
    ],
    "speed_of_light": [],
    "black_holes":    [("stephen_hawking", "studied by", None)],
    "stephen_hawking": [
        ("brief_history",    "wrote",       None),
        ("cambridge",        "taught at",   None),
    ],
    "brief_history":  [],
    "cambridge":      [],
    "ernest_rutherford":   [("gold_foil_experiment", "conducted", None)],
    "gold_foil_experiment":[("atom",                  "revealed",  None)],
    "atom":                [],
}


# ── Demo entry point ─────────────────────────────────────────────────────────

def main() -> None:
    # The same adapter wraps the *full* knowledge graph; both phases share
    # it. Phase 1 reads all of V; Phase 2 receives a restricted view.
    graph_full = DictGraphAdapter(adjacency=ADJACENCY, node_text=NODE_TEXT)
    seeds      = ["marie_curie", "element", "country"]
    query      = "Marie Curie discovered element named after country"

    print("=" * 78)
    print("Hybrid GraphRAG — End-to-End Demo")
    print(f"  Query  : {query}")
    print(f"  Seeds  : {seeds}")
    print(f"  |V|    : {len(NODE_TEXT)} nodes, {sum(len(v) for v in ADJACENCY.values())} edges")
    print("=" * 78)

    # ── Configuration (paper Table II, tuned for this toy graph) ────────────
    # θ_noise is set high to defer to mass saturation (τ_sat) as the primary
    # cutoff trigger. See src/eappr/demo.py for a detailed note on why.
    phase1_cfg = Phase1Config(
        alpha=0.85,
        convergence_eps=1e-6,
        max_iterations=200,
        theta_noise=1.00,        # large ⇒ defer to mass saturation
        tau_sat=0.90,
        min_subgraph_size=5,
    )
    vgbs_cfg = VGBSConfig(
        beam_width=4,
        max_depth=2,
        gamma=0.7,
        cosine_unit="shift",
        ppr_normalization="none",       # already locally normalized by Phase 1
        forbid_revisit=True,
        dedup_by_node_sequence=True,
        keep_terminal_paths=False,      # see note in vgbs/demo.py
    )

    # ── One call drives both phases (see src.retriever.HybridRetriever) ──────
    retriever = HybridRetriever(
        embedder=HashingBowEmbedder(dim=2048),
        phase1_config=phase1_cfg,
        vgbs_config=vgbs_cfg,
    )
    out = retriever.retrieve(query=query, seeds=seeds, graph=graph_full)
    p1, result = out.phase1, out.phase2

    print("\nPhase 1 — Entropy-Aware Personalized PageRank")
    print("-" * 78)
    print(p1.render_subgraph(NODE_TEXT))
    print("\nEntropy / Mass Trace")
    print("-" * 78)
    print(p1.render_trace())
    print("\nPhase 1 telemetry")
    print("-" * 78)
    for k, v in p1.stats.items():
        print(f"  {k:>20}: {v}")

    print("\nPhase 2 — Vector-Guided Beam Search (operating on C_{k-1})")
    print("-" * 78)
    print(result.render(node_text=NODE_TEXT))

    if result.paths:
        print("\nPer-hop score decomposition (top chain)")
        print("-" * 78)
        for i, hop in enumerate(result.paths[0].hops, start=1):
            print(
                f"  hop {i}: {NODE_TEXT.get(hop.source, hop.source)} "
                f"--{hop.relation}--> {NODE_TEXT.get(hop.target, hop.target)}\n"
                f"          S_sem={hop.sem_score:.4f}  "
                f"p_j={hop.ppr_score:.4f}  "
                f"S_total={hop.hybrid_score:.4f}  "
                f"log(S_total)={hop.log_score:+.4f}"
            )

    print("\nPhase 2 telemetry")
    print("-" * 78)
    for k, v in result.stats.items():
        print(f"  {k:>20}: {v}")

    # ── Ablation: contrast Phase 1's adaptive cutoff with a flat top-k ──────
    print("\nAblation — adaptive cutoff vs. static top-k")
    print("-" * 78)
    print(f"  adaptive  C_{{k-1}}  : |C|={len(p1.candidate_nodes):>2d}  "
          f"mass={p1.stats['retained_mass']:.4f}  "
          f"reason={p1.cutoff_reason}")
    for static_k in (3, 5, 8, len(p1.ppr_global)):
        topk = sorted(p1.ppr_global.items(), key=lambda kv: kv[1], reverse=True)[:static_k]
        mass = sum(v for _, v in topk)
        print(f"  static top-{static_k:<2d}      : |C|={static_k:>2d}  mass={mass:.4f}")


if __name__ == "__main__":
    main()
