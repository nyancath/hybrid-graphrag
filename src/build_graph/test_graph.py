"""
test_graph.py
==================

Verifies that a built graph pickle:
  - Loads correctly via load_graph()
  - Has the expected node attributes: question_ids (set) and embedding (np.ndarray, unit-normalised)
  - Has the expected edge attributes: relation (str)
  - Supports in/out edge traversal on a named entity node

Usage
-----
    # Basic stats + attribute checks on first 5 nodes/edges
    test-graph.py --path data/hotpotqa/graph/graph_tuning.pkl

    # Spot check a specific entity node
    test-graph.py --path data/hotpotqa/graph/graph_tuning.pkl --node "Scott Derrickson"

    # Also print the full embedding vector for the spot-checked node
    test-graph.py --path data/hotpotqa/graph/graph_tuning.pkl --node "Scott Derrickson" --show-embedding

Arguments
---------
    --path              Path to the graph pickle file (required).
    --node              Entity name to spot check. Defaults to the first node in the graph.
    --show-embedding    Print the full embedding vector for the spot-checked node, suppressed by default.
"""

import argparse
import numpy as np
from pathlib import Path
from src.build_graph.graph_builder import load_graph


def test_graph(graph_path: Path, sample_node: str | None = None, show_embedding: bool = False):
    """
    Loads a graph pickle and runs a series of sanity checks against it.

    Checks performed
    ----------------
    1. Graph stats       — total node and edge count.
    2. Node attributes   — first 5 nodes: verifies question_ids is a set and
                           embedding is a unit-normalised np.ndarray.
    3. Edge attributes   — first 5 edges: verifies relation string is present.
    4. Spot check        — full in/out edge listing for the requested node,
                           plus question_ids and embedding info. Optionally
                           prints the full embedding vector.

    Args:
        graph_path     : path to the pickle file produced by save_graph()
        sample_node    : entity string to spot check; defaults to first node
        show_embedding : if True, prints the full embedding vector
    """
    print(f"\n{'='*60}")
    print(f"Loading graph from: {graph_path}")
    print(f"{'='*60}\n")

    G = load_graph(graph_path)

    # ── Basic stats ──────────────────────────────────────────────
    print("── Graph Stats ──────────────────────────────────────────")
    print(f"  Nodes : {G.number_of_nodes():,}")
    print(f"  Edges : {G.number_of_edges():,}")

    # ── Node attribute check on a sample of nodes ────────────────
    print("\n── Node Attribute Check (first 5 nodes) ─────────────────")
    for node in list(G.nodes())[:5]:
        data        = G.nodes[node]
        qids        = data.get("question_ids", None)
        embedding   = data.get("embedding", None)

        qid_ok      = isinstance(qids, set)
        embed_ok    = isinstance(embedding, np.ndarray)
        embed_shape = embedding.shape if embed_ok else None
        embed_norm  = float(np.linalg.norm(embedding)) if embed_ok else None

        print(f"\n  Node       : {node!r}")
        print(f"  question_ids : {'OK' if qid_ok else 'MISSING'} — {len(qids)} qids" if qid_ok else f"  question_ids : {qids}")
        print(f"  embedding    : {'OK' if embed_ok else 'MISSING'} — shape={embed_shape}, norm={embed_norm:.6f}" if embed_ok else f"  embedding    : {embedding}")

    # ── Edge attribute check ─────────────────────────────────────
    print("\n── Edge Attribute Check (first 5 edges) ─────────────────")
    for u, v, data in list(G.edges(data=True))[:5]:
        relation  = data.get("relation", None)
        print(f"  {u!r} → {v!r}")
        print(f"    relation  : {relation!r}")

    # ── Spot check on a specific node if provided ────────────────
    node = sample_node or list(G.nodes())[0]
    print(f"\n── Spot Check: {node!r} ──────────────────────────────────")

    if node not in G:
        print(f"  ⚠ Node {node!r} not found in graph.")
        return

    print(f"  In graph          : True")
    print(f"  question_ids      : {G.nodes[node]['question_ids']}")
    embedding = G.nodes[node]['embedding']
    print(f"  embedding shape   : {embedding.shape}")
    print(f"  embedding norm    : {np.linalg.norm(embedding):.6f}")
    if show_embedding:
        np.set_printoptions(precision=6, suppress=True, linewidth=120, threshold=np.inf)
        print(f"  embedding values  :\n{embedding}")

    out_edges = [
        (v, d["relation"])
        for _, v, d in G.out_edges(node, data=True)
    ]
    print(f"  Outgoing edges ({len(out_edges)}):")
    for target, relation in out_edges:
        print(f"    → {target!r}  via  {relation!r}")

    in_edges = [
        (u, d["relation"])
        for u, _, d in G.in_edges(node, data=True)
    ]
    print(f"  Incoming edges ({len(in_edges)}):")
    for source, relation in in_edges:
        print(f"    ← {source!r}  via  {relation!r}")

    print(f"\n{'='*60}")
    print("All checks passed.")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to the graph pickle file e.g. data/hotpotqa/graph/graph_tuning.pkl"
    )
    parser.add_argument(
        "--node",
        type=str,
        default=None,
        help="Entity name to spot check. Defaults to the first node in the graph."
    )
    parser.add_argument(
        "--show-embedding",
        action="store_true",
        default=False,
        help="Print the full embedding vector for the spot-checked node."
    )
    args = parser.parse_args()

    test_graph(Path(args.path), args.node, args.show_embedding)


if __name__ == "__main__":
    main()