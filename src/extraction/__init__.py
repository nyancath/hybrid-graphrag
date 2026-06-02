"""
extraction/
===========
Data extraction layer: NER and OpenIE-based triple extraction.

Modules:
  - ner_extractor.py: Named Entity Recognition
  - openie_extraction.py: Open Information Extraction & hallucination filtering
  - openie_extractor.py: Orchestrates NER + OpenIE pipeline

Public API:
  from src.extraction import extract_ner, extract_openie, run_extraction
"""

from .ner_extractor import extract_ner
from .openie_extraction import extract_openie, filter_hallucinated_triples
from .openie_extractor import run_extraction

__all__ = [
    "extract_ner",
    "extract_openie",
    "filter_hallucinated_triples",
    "run_extraction",
]
