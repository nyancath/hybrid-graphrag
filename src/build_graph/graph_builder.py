"""
graph_builder.py
================
HippoRAG-style phrase-level KG with question_ids[] on nodes.
No passage nodes. No passage edges. Just:
  - phrase nodes (with question_ids)
  - relation edges
  - synonym edges (cosine sim >= SYNONYM_THRESHOLD)

Usage:
    build-graph --split tuning
    build-graph --split full
    build-graph --samples 10
    build-graph --samples 10 --save-json
"""

import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
from tqdm import tqdm

import nltk    
import argparse

from nltk.corpus import stopwords
from src.clients.embedder import get_embed_fn
from src.settings import settings
from src.logger import get_logger

logger = get_logger(__name__)

nltk.download('stopwords', quiet=True)

STOP_WORDS = set(stopwords.words('english'))

PRONOUNS = {
    "he", "she", "it", "they", "him", "her", "them", "we", "i",
    "his", "its", "their", "our", "my", "your", "hers", "theirs"
}

INVALID_NODES = STOP_WORDS | PRONOUNS


def _is_valid_node(text: str) -> bool:
    """
    Checks whether a string is a valid graph node by rejecting English stopwords
    and pronouns. Prevents low-quality nodes from polluting the graph and
    distorting PPR score distribution.    

    Args:
        text: entity string to validate
    Returns:
        True if the string is a valid entity node, False if it should be dropped.
    """
    return text.lower().strip() not in INVALID_NODES


def build_graph(triples_path: Path) -> nx.MultiDiGraph:
    """
    Builds a phrase-level knowledge graph from extracted triples.
    Each unique entity string becomes a node. Each triple becomes a directed
    relation edge. Nodes with invalid text (stopwords, pronouns) are skipped
    along with their triples.

    question_ids are only attributed to nodes when the source triple comes from
    a supporting sentence (is_supporting=True). Non-supporting triples still
    contribute edges for graph connectivity but do not affect question_ids.

    Node attrs : question_ids (set[str])
    Edge attrs : relation (str), edge_type="relation"    

    Args:
        triples_path: path to the JSONL file produced by openie_extractor.py

    Returns:
        nx.MultiDiGraph with phrase nodes and directed relation edges.
    """
    G = nx.MultiDiGraph()

    with open(triples_path, encoding="utf-8") as f:
        for line in tqdm(f, desc="Building graph"):
            record        = json.loads(line)
            qid           = record["qid"]
            is_supporting = record["is_supporting"]
            triples       = record["triples"]

            for s, r, o in triples:
                if not _is_valid_node(s) or not _is_valid_node(o):
                    continue
                if not G.has_node(s):
                    G.add_node(s, question_ids=set())
                if not G.has_node(o):
                    G.add_node(o, question_ids=set())

                if is_supporting:
                    G.nodes[s]["question_ids"].add(qid)
                    G.nodes[o]["question_ids"].add(qid)

                G.add_edge(s, o, relation=r, edge_type="relation")

    logger.info(f"[graph_builder] Nodes: {G.number_of_nodes():,}")
    logger.info(f"[graph_builder] Relation edges: {G.number_of_edges():,}")
    return G


def add_synonym_edges(
    G: nx.MultiDiGraph,
    embed_fn,
    threshold: float = 0.8,
    batch_size: int = 512,
) -> nx.MultiDiGraph:
    """
    Embeds all phrase nodes and adds undirected synonym edges between any two nodes
    whose embedding cosine similarity meets or exceeds the threshold. Both directions
    are stored so synonym edges behave as undirected during traversal.

    Processes the similarity matrix in row batches to avoid OOM on large graphs.

    Edge attrs : edge_type="synonym"

    Args:
        G         : graph from build_graph()
        embed_fn  : callable (list[str]) -> np.ndarray of shape (N, d),
                    returned by embedder.get_embed_fn()
        threshold : cosine similarity cutoff above which two nodes are considered synonyms
        batch_size: number of nodes to embed per API call and to process per similarity batch


    Returns:
        The same graph G with synonym edges added in-place.
    """
    nodes = list(G.nodes())

    all_vecs = []
    for i in tqdm(range(0, len(nodes), batch_size), desc="Embedding nodes"):
        batch = nodes[i : i + batch_size]
        vecs  = embed_fn(batch)
        all_vecs.append(vecs)

    mat = np.vstack(all_vecs)

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    mat = mat / norms

    added = 0
    for i in tqdm(range(0, len(nodes), batch_size), desc="Adding synonym edges"):
        sims       = mat[i : i + batch_size] @ mat.T
        rows, cols = np.where(sims >= threshold)

        for local_r, c in zip(rows, cols):
            global_r = i + local_r
            if global_r >= c:
                continue
            u, v = nodes[global_r], nodes[c]
            G.add_edge(u, v, edge_type="synonym")
            G.add_edge(v, u, edge_type="synonym")
            added += 1

    logger.info(f"[graph_builder] Synonym edges added: {added:,}")
    return G


def save_graph(G: nx.MultiDiGraph, path: Path):
    """
    Serializes the full graph object to disk as a pickle file.
    Creates parent directories if they do not exist.  

    Args:
        G   : built graph to save
        path: file path to write the pickle to

    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(G, f)
    logger.info(f"[graph_builder] Saved → {path}")


def load_graph(path: Path) -> nx.MultiDiGraph:
    """
    Deserializes and returns the graph object from disk.  

    Args:
        path: path to a pickle file produced by save_graph()

    Returns:
        nx.MultiDiGraph with all node and edge attributes intact.
    """
    with open(path, "rb") as f:
        return pickle.load(f)


def save_graph_json(G: nx.MultiDiGraph, path: Path):
    """
    Saves the graph as a human-readable JSON file for inspection and debugging.
    Not intended for use in the pipeline — use save_graph/load_graph for that.
    Creates parent directories if they do not exist.

    Args:
        G   : built graph to export
        path: file path to write the JSON to

    Returns:
        None
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    data = {
        "nodes": [
            {
                "id": n,
                "question_ids": list(G.nodes[n]["question_ids"]),
            }
            for n in G.nodes()
        ],
        "edges": [
            {
                "source": u,
                "target": v,
                "relation": d.get("relation", ""),
                "edge_type": d.get("edge_type", ""),
            }
            for u, v, d in G.edges(data=True)
        ],
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"[graph_builder] JSON saved → {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["tuning", "full"],
        default="tuning",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override: use only first N questions (for quick testing)"
    )
    parser.add_argument(
        "--save-json",
        action="store_true",
        default=False,
        help="Also save a human-readable JSON version (for debugging small runs only)"
    )
    args = parser.parse_args()

    suffix       = f"_{args.samples}" if args.samples else f"_{args.split}"
    triples_path = settings.data_dir / "hotpotqa" / "openie" / f"triples{suffix}.jsonl"
    graph_path   = settings.data_dir / "hotpotqa" / "graph"  / f"graph{suffix}.pkl"

    logger.info(f"[graph_builder] Triples : {triples_path}")
    logger.info(f"[graph_builder] Output  : {graph_path}\n")

    G = build_graph(triples_path)
    G = add_synonym_edges(G, embed_fn=get_embed_fn(), threshold=settings.synonym_threshold)
    save_graph(G, graph_path)

    if args.save_json:
        save_graph_json(G, graph_path.with_suffix(".json"))