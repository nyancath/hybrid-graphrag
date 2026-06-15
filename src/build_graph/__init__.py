"""
build_graph/
============
Graph building layer: Convert extraction output to phrase-level knowledge graph.

Modules:
  - graph_builder.py: Constructs KG with relation, question_ids and embeddings on nodes
  - test_graph.py: Utility for testing the integrity of graph pickle files

Public API:
  from src.build_graph import build_graph, merge_synonym_nodes, save_graph, load_graph, test_graph
"""

from .graph_builder import build_graph, merge_synonym_nodes, save_graph, load_graph
from .test_graph import test_graph

__all__ = [
    "build_graph",
    "merge_synonym_nodes",
    "save_graph",
    "load_graph",
    "test_graph",
]
