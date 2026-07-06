"""
answer_generator.py
===================
Downstream answer generation (paper §III-C, "Downstream Generation").

Consumes the output of the two-phase retriever — the
top-B explicit reasoning paths — serializes them into numbered relational chains,
and asks the generator LLM to produce a final answer grounded solely in those
chains.

    from src.clients.embedder import get_embedder
    from src.retriever import HybridRetriever
    from src.generation import generate_answer

    retriever = HybridRetriever(embedder=get_embedder(), seed_retriever=...)
    result    = retriever.retrieve(query=Q, seeds=None, graph=graph)
    answer    = generate_answer(Q, result)
    print(answer.answer, "—", answer.rationale)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Hashable

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.settings import settings
from src.logger import get_logger
from src.prompts import answer_prompts
from src.clients.extractor import get_extractor_client
from src.retriever import HybridResult

logger = get_logger(__name__)

NodeId = Hashable

FALLBACK_ANSWER = "insufficient information"


# ── Result ───────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class AnswerResult:
    """The generated answer plus the context it was grounded in.

    Attributes:
        query (str): The user question Q.
        answer (str): The concise generated answer (HotpotQA-style span / yes-no).
        rationale (str): One or two sentences explaining the answer.
        paths_rendered (list[str]): The reasoning paths (as rendered chains) that
            were injected into the generator's context — the provenance of the answer.
        raw (str): Raw LLM response text (empty when the LLM was not called).
    """

    query: str
    answer: str
    rationale: str = ""
    paths_rendered: list[str] = field(default_factory=list)
    raw: str = ""


# ── Public API ───────────────────────────────────────────────────────────────

def generate_answer(
    query: str,
    result: HybridResult,
    *,
    node_text: dict[NodeId, str] | None = None,
    top_b: int | None = None,
    client: OpenAI | None = None,
) -> AnswerResult:
    """Generate a final answer from a Hybrid retrieval result.

    Args:
        query (str): The user question Q.
        result (HybridResult): Output of :meth:`HybridRetriever.retrieve`; only
            ``result.paths`` (the top-B reasoning chains) is used as context.
        node_text (dict[NodeId, str] | None, optional): Maps node ids to
            human-readable labels for rendering. When ``None``, ``str(node)`` is
            used (graph nodes are already surface phrases). Defaults to `None`.
        top_b (int | None, optional): Cap on how many paths to feed the LLM. When
            ``None``, all of ``result.paths`` are used (already bounded by the
            beam width B). Defaults to `None`.
        client (OpenAI | None, optional): OpenAI-compatible chat client. When
            ``None``, the project client is built via
            :func:`src.clients.extractor.get_extractor_client`. Inject a stub for
            offline use. Defaults to `None`.

    Returns:
        AnswerResult: The concise answer, its rationale, and the reasoning paths
        used as provenance. When no paths were retrieved, returns the
        ``FALLBACK_ANSWER`` without issuing an LLM call.
    """
    paths = result.paths if top_b is None else result.paths[:top_b]
    paths_rendered = [p.render(node_text) for p in paths]

    if not paths_rendered:
        logger.warning("[answer-gen] no reasoning paths retrieved; returning fallback")
        return AnswerResult(
            query=query,
            answer=FALLBACK_ANSWER,
            rationale="No reasoning paths were retrieved for this question.",
            paths_rendered=[],
            raw="",
        )

    client = client or get_extractor_client()
    paths_block = _serialize_paths(paths_rendered)
    raw = _complete(query, paths_block, client)
    answer, rationale = _parse_answer(raw)
    return AnswerResult(
        query=query,
        answer=answer,
        rationale=rationale,
        paths_rendered=paths_rendered,
        raw=raw,
    )


# ── Internals ────────────────────────────────────────────────────────────────

def _serialize_paths(paths_rendered: list[str]) -> str:
    """Number the rendered reasoning chains into the context block for the prompt."""
    return "\n".join(f"{i}. {chain}" for i, chain in enumerate(paths_rendered, start=1))


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def _complete(question: str, paths_block: str, client: OpenAI) -> str:
    """Issue the answer-generation chat call; retries with exponential backoff.

    Args:
        question: the user question Q.
        paths_block: numbered reasoning-path context block.
        client: OpenAI-compatible client pointed at the generator endpoint.

    Returns:
        Raw response text from the LLM.
    """
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": answer_prompts.SYSTEM_PROMPT},
            *answer_prompts.FEW_SHOT,
            {
                "role": "user",
                "content": answer_prompts.USER_TEMPLATE.format(
                    question=question, paths=paths_block
                ),
            },
        ],
        temperature=0,
        max_tokens=1024,
        response_format={"type": "json_object"},
    )
    return (response.choices[0].message.content or "").strip()


def _parse_answer(raw: str) -> tuple[str, str]:
    """Parse the LLM's JSON answer into ``(answer, rationale)``.

    Handles markdown fences, empty responses, and malformed JSON gracefully,
    falling back to ``FALLBACK_ANSWER`` on any parse failure.

    Args:
        raw: raw string response from the LLM.

    Returns:
        Tuple of ``(answer, rationale)``; both are stripped strings.
    """
    if not raw:
        logger.warning("[answer-gen] WARNING: empty raw response")
        return FALLBACK_ANSWER, ""
    cleaned = _strip_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.warning(f"[answer-gen] JSON parse failed: {e}")
        logger.warning(f"[answer-gen] Raw was: {repr(cleaned[:300])}")
        return FALLBACK_ANSWER, ""
    if not isinstance(data, dict):
        logger.warning(f"[answer-gen] unexpected JSON shape: {repr(cleaned[:300])}")
        return FALLBACK_ANSWER, ""
    answer = str(data.get("answer", "") or "").strip() or FALLBACK_ANSWER
    rationale = str(data.get("rationale", "") or "").strip()
    return answer, rationale


def _strip_fences(raw: str) -> str:
    """Remove markdown code fences so the content parses as JSON."""
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()


__all__ = ["AnswerResult", "FALLBACK_ANSWER", "generate_answer"]
