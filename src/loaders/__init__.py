"""
loaders/
========
Data loading layer: Dataset preparation and loading.

Modules:
  - hotpotqa_loader.py: HotpotQA dataset download and preprocessing

Public API:
  from src.loaders import load_questions, load_supporting_facts_lookup
"""

from .hotpotqa_loader import load_questions, load_supporting_facts_lookup

__all__ = [
    "load_questions",
    "load_supporting_facts_lookup",
]
