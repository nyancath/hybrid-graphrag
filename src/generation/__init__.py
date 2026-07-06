"""
generation/
===========
Downstream answer generation.

Turns the top-B reasoning paths from :class:`~src.retriever.HybridRetriever` into
an answer::

    HybridResult.paths  ──serialize──▶  numbered relational chains
                        ──LLM──▶        {"answer": ..., "rationale": ...}
"""

from .answer_generator import AnswerResult, FALLBACK_ANSWER, generate_answer

__all__ = ["AnswerResult", "FALLBACK_ANSWER", "generate_answer"]
