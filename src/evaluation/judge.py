"""
judge.py
========
Pairwise LLM-as-judge win-rate metric for the hybrid-graphrag evaluation pipeline.

Reproduces the PathRAG methodology: for each question the judge is shown two
answers and picks a winner on each of five dimensions — Comprehensiveness,
Diversity, Logicality, Coherence, Relevance. The **win rate** is the fraction of
questions a method is preferred on a given dimension.

Answer A is Hybrid GraphRAG (this system); Answer B is PathRAG (the baseline).
To cancel the LLM's tendency to favour whichever answer appears first, each pair
is judged twice with the slots swapped (``swap=True``): a method wins a dimension
only if it is preferred in *both* orderings; a disagreement is a tie.

The judge is GPT-4o-mini (``settings.judge_model``), reached through the existing
OpenAI-compatible client — independent of the generator model.
"""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.logger import get_logger
from src.prompts import judge_prompts
from src.utils import strip_fences

logger = get_logger(__name__)

# Internal lowercase keys. The prompt emits "Comprehensiveness", "logicality",
# etc.; parsing is case-insensitive and normalises to these.
DIMENSIONS = ["comprehensiveness", "diversity", "logicality", "coherence", "relevance"]

# Method labels used throughout aggregation.
OURS, PATHRAG, TIE = "ours", "pathrag", "tie"


# ── Single verdict ───────────────────────────────────────────────────────────

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def judge_pair_once(
    question: str, answer1: str, answer2: str, client: OpenAI, model: str
) -> dict[str, str]:
    """Ask the judge to pick a winner per dimension for one ordered answer pair.

    Sends a one-shot, temperature-0 request and parses the JSON verdict. Retries
    up to 3 times with exponential backoff.

    Args:
        question: the question both answers respond to.
        answer1: the answer placed in the "Answer 1" slot.
        answer2: the answer placed in the "Answer 2" slot.
        client: OpenAI-compatible chat client (the judge endpoint).
        model: judge model name (e.g. ``"gpt-4o-mini"``).

    Returns:
        Mapping of each dimension in :data:`DIMENSIONS` to ``"1"`` or ``"2"``
        (the winning slot).

    Raises:
        ValueError: if the response cannot be parsed into a winner for every
            dimension. Callers treat this as a skip.
    """
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": judge_prompts.PROMPT_TEMPLATE.format(
                    query=question, answer1=answer1, answer2=answer2
                ),
            },
        ],
        temperature=0,
        max_tokens=1024,
        response_format={"type": "json_object"},
    )
    return _parse_winners((response.choices[0].message.content or "").strip())


def _parse_winners(raw: str) -> dict[str, str]:
    """Parse the judge's JSON verdict into a winning slot (``"1"``/``"2"``) per dimension.

    Handles markdown code fences and dimension keys in any case. Each dimension's
    value may be a nested ``{"Winner": ..., "Explanation": ...}`` object or a bare
    winner string; the winner is normalised from forms like ``"Answer 1"``,
    ``"answer1"``, or ``"1"``.

    Args:
        raw: raw string response from the judge LLM.

    Returns:
        Mapping of every dimension to ``"1"`` or ``"2"``.

    Raises:
        ValueError: on empty output, invalid JSON, or a missing/unparseable
            winner for any dimension.
    """
    if not raw:
        raise ValueError("empty judge response")

    raw = strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"judge JSON parse failed: {e}; raw was {raw[:300]!r}") from e

    if not isinstance(data, dict):
        raise ValueError(f"judge response was not a JSON object: {raw[:300]!r}")

    # Case-insensitive lookup of the response keys.
    lowered = {str(k).lower(): v for k, v in data.items()}

    winners: dict[str, str] = {}
    for dim in DIMENSIONS:
        if dim not in lowered:
            raise ValueError(f"judge response missing dimension {dim!r}: {raw[:300]!r}")
        cell = lowered[dim]
        winner = cell.get("Winner") if isinstance(cell, dict) else cell
        winners[dim] = _normalize_winner(winner, dim, raw)
    return winners


def _normalize_winner(winner: Any, dim: str, raw: str) -> str:
    """Reduce a winner value like ``"Answer 1"`` / ``"answer2"`` / ``2`` to ``"1"``/``"2"``."""
    text = str(winner).strip().lower()
    if "1" in text:
        return "1"
    if "2" in text:
        return "2"
    raise ValueError(f"unparseable winner {winner!r} for {dim!r}: {raw[:300]!r}")


# ── Pairwise judging with position-swap ──────────────────────────────────────

def judge_pair(
    question: str,
    ours: str,
    pathrag: str,
    client: OpenAI,
    model: str,
    *,
    swap: bool = True,
) -> dict[str, str]:
    """Judge one (ours vs pathrag) pair, optionally counterbalancing position bias.

    With ``swap=True`` the pair is judged twice — once with our answer in slot 1
    and once in slot 2 — and a method wins a dimension only if preferred in both
    orderings; a flip is a tie. With ``swap=False`` a single ordering is used.

    Args:
        question: the shared question.
        ours: Hybrid GraphRAG's answer (method ``"ours"``).
        pathrag: PathRAG's answer (method ``"pathrag"``).
        client: OpenAI-compatible chat client.
        model: judge model name.
        swap: whether to run both orderings and combine.

    Returns:
        Mapping of each dimension to a method label: ``"ours"``, ``"pathrag"``, or
        ``"tie"``.
    """
    # Round 1: ours = slot 1, pathrag = slot 2.
    r1 = judge_pair_once(question, ours, pathrag, client, model)
    r1_methods = {dim: (OURS if slot == "1" else PATHRAG) for dim, slot in r1.items()}

    if not swap:
        return r1_methods

    # Round 2: pathrag = slot 1, ours = slot 2.
    r2 = judge_pair_once(question, pathrag, ours, client, model)
    r2_methods = {dim: (PATHRAG if slot == "1" else OURS) for dim, slot in r2.items()}

    return {
        dim: (r1_methods[dim] if r1_methods[dim] == r2_methods[dim] else TIE)
        for dim in DIMENSIONS
    }


# ── Aggregation ──────────────────────────────────────────────────────────────

def compute_winrate_stats(
    pairs: list[dict[str, Any]],
    client: OpenAI,
    model: str,
    *,
    swap: bool = True,
) -> dict[str, Any]:
    """Judge a list of joined answer pairs and aggregate win rates per dimension.

    Pairs that raise during judging (unparseable verdict after retries) are logged
    and skipped, counted in ``n_skipped``. (Empty/fallback answers are expected to
    be filtered out before this call, during the join.)

    Args:
        pairs: joined records, each with ``qid``, ``type``, ``question``, ``ours``
            (our answer text), and ``pathrag`` (baseline answer text).
        client: OpenAI-compatible chat client (the judge endpoint).
        model: judge model name.
        swap: whether each pair is judged in both orderings (position-bias control).

    Returns:
        Dict with keys:
            "methods":      {"a": "hybrid_graphrag", "b": "pathrag"}
            "swap":         bool
            "overall":      {dim: {ours_wins, pathrag_wins, ties,
                                   ours_win_rate, pathrag_win_rate, tie_rate}}
            "by_type":      {question_type: {dim: {same fields}}}
            "per_question": [{qid, type, winners: {dim: "ours"|"pathrag"|"tie"}}]
            "n":            number of pairs actually judged
            "n_skipped":    number of pairs skipped (judge/parse failure)
    """
    per_question: list[dict[str, Any]] = []
    # {scope: {dim: {method: count}}}
    overall_counts: dict[str, dict[str, int]] = {
        dim: defaultdict(int) for dim in DIMENSIONS
    }
    by_type_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {dim: defaultdict(int) for dim in DIMENSIONS}
    )
    n_skipped = 0

    for pair in pairs:
        qid = pair.get("qid")
        try:
            winners = judge_pair(
                pair["question"], pair["ours"], pair["pathrag"], client, model, swap=swap
            )
        except Exception as e:  # noqa: BLE001 — one bad verdict must not abort the batch
            logger.warning(f"[judge] {qid}: skipped — {type(e).__name__}: {e}")
            n_skipped += 1
            continue

        q_type = pair.get("type") or "unknown"
        per_question.append({"qid": qid, "type": q_type, "winners": winners})
        for dim, method in winners.items():
            overall_counts[dim][method] += 1
            by_type_counts[q_type][dim][method] += 1

    n = len(per_question)

    return {
        "methods": {"a": "hybrid_graphrag", "b": "pathrag"},
        "swap": swap,
        "overall": {dim: _rates(overall_counts[dim], n) for dim in DIMENSIONS},
        "by_type": {
            t: {dim: _rates(counts[dim], _dim_total(counts[dim])) for dim in DIMENSIONS}
            for t, counts in by_type_counts.items()
        },
        "per_question": per_question,
        "n": n,
        "n_skipped": n_skipped,
    }


def _dim_total(counts: dict[str, int]) -> int:
    """Total judged questions for one dimension within a scope."""
    return counts.get(OURS, 0) + counts.get(PATHRAG, 0) + counts.get(TIE, 0)


def _rates(counts: dict[str, int], total: int) -> dict[str, float | int]:
    """Turn win/tie counts into counts + fractions (rates sum to 1 when total > 0)."""
    ours_wins = counts.get(OURS, 0)
    pathrag_wins = counts.get(PATHRAG, 0)
    ties = counts.get(TIE, 0)

    def _rate(x: int) -> float:
        return x / total if total else 0.0

    return {
        "ours_wins": ours_wins,
        "pathrag_wins": pathrag_wins,
        "ties": ties,
        "ours_win_rate": _rate(ours_wins),
        "pathrag_win_rate": _rate(pathrag_wins),
        "tie_rate": _rate(ties),
    }
