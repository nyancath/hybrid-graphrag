"""
build_graph/
============
Graph building layer: Convert extraction output to phrase-level knowledge graph.

Modules:
  - graph_builder.py: Constructs KG with relation + synonym edges, question_ids on nodes

Public API:
  from src.build_graph import build_graph, merge_synonym_nodes, save_graph, load_graph
"""

from .graph_builder import build_graph, merge_synonym_nodes, save_graph, load_graph

__all__ = [
    "build_graph",
    "merge_synonym_nodes",
    "save_graph",
    "load_graph",
]
