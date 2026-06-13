"""
Phase 1 / EAPPR — Entropy-Aware Personalized PageRank Demo
===========================================================

A self-contained, offline demonstration of Phase 1 only.

The toy knowledge graph contains a *core* Curie cluster (relevant to the query seed) and a *peripheral* Einstein
cluster connected via a single bridge edge. This gives the entropy-aware cutoff something real to do: PPR mass
must drain from the relevant cluster into the noisy peripherals before the trigger fires.

Run
---
    uv run python -m src.eappr.demo
"""

from __future__ import annotations

from ..graph import DictGraphAdapter
from .pipeline import Phase1Config, Phase1Pipeline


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
    graph_full = DictGraphAdapter(adjacency=ADJACENCY, node_text=NODE_TEXT)
    seeds      = ["marie_curie"]
    query      = "Marie Curie discovered element named after country"

    print("=" * 78)
    print("Phase 1 — Entropy-Aware Personalized PageRank Demo")
    print(f"  Query  : {query}")
    print(f"  Seeds  : {seeds}")
    print(f"  |V|    : {len(NODE_TEXT)} nodes, {sum(len(v) for v in ADJACENCY.values())} edges")
    print("=" * 78)

    # Note on θ_noise interpretation
    # --------------------------------
    # On heavy-tailed PPR distributions ΔH_k is monotonically decreasing because each successive node
    # contributes less mass than its predecessor. The literal entropy-spike trigger therefore fires at the
    # smallest admissible k. We default θ_noise high (effectively disabling it) and let mass saturation τ_sat
    # be the deciding cutoff. The entropy trace is still exposed for ablation studies.
    phase1_cfg = Phase1Config(
        alpha=0.85,
        convergence_eps=1e-6,
        max_iterations=200,
        theta_noise=1.00,        # large ⇒ defer to mass saturation
        tau_sat=0.90,
        min_subgraph_size=5,
    )
    phase1 = Phase1Pipeline(config=phase1_cfg)
    p1     = phase1.run(graph=graph_full, seeds=seeds)

    print("\nCandidate Subgraph C_{k-1}")
    print("-" * 78)
    print(p1.render_subgraph(NODE_TEXT))
    print("\nOne-Hop Recovery → Working Subgraph C⁺")
    print("-" * 78)
    print(p1.render_recovery(NODE_TEXT))
    print("\nEntropy / Mass Trace")
    print("-" * 78)
    print(p1.render_trace())
    print("\nTelemetry")
    print("-" * 78)
    for k, v in p1.stats.items():
        print(f"  {k:>20}: {v}")

    # ── Ablation: adaptive cutoff vs. static top-k ───────────────────────────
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
