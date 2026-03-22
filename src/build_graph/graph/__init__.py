"""
TERAG: Text-based Entity Relation Augmented Generation

A professional framework for knowledge graph construction and 
retrieval-augmented generation (RAG) on multi-hop QA datasets.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from graph.extraction import ConceptExtractor
from graph.graph import GraphBuilder


__all__ = [
    "ConceptExtractor",
    "GraphBuilder",
]

