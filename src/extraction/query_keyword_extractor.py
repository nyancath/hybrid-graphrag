"""
query_keyword_extractor.py
==========================
Query key-entity extraction — the keyword set K of Eq. 1 (paper §III-A-1).

Mirrors :mod:`src.extraction.ner_extractor`: a one-shot, temperature-0 LLM call
with retry/backoff that returns a flat list of keyword strings parsed from a
JSON object. Those keywords are embedded and matched against graph nodes to pick
the seed set S.
"""

import json
import re

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.settings import settings
from src.logger import get_logger
from src.prompts import query_keyword_prompts

logger = get_logger(__name__)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_query_keywords(query: str, client: OpenAI) -> list[str]:
    """Extract key entities / noun phrases from a question (paper §III-A-1).

    Sends a one-shot prompt to the LLM and parses the JSON response. Retries up
    to 3 times with exponential backoff on failure.

    Args:
        query: the natural-language question Q.
        client: OpenAI-compatible client pointed at the LLM endpoint.

    Returns:
        Ordered, de-duplicated list of keyword strings. Empty list if the LLM
        call yields nothing parseable after retries.
    """
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": query_keyword_prompts.SYSTEM_PROMPT},
            *query_keyword_prompts.FEW_SHOT,
            {
                "role": "user",
                "content": query_keyword_prompts.USER_TEMPLATE.format(query=query),
            },
        ],
        temperature=0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    return _parse_keywords(response.choices[0].message.content.strip())


def _parse_keywords(raw: str) -> list[str]:
    """Parse the LLM response into an ordered, de-duplicated keyword list.

    Handles markdown code fences, empty responses, and malformed JSON
    gracefully.

    Args:
        raw: raw string response from the LLM.

    Returns:
        List of keyword strings. Returns empty list on any parse failure.
    """
    if not raw:
        logger.warning("[query-keywords] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"[query-keywords] JSON parse failed: {e}")
        logger.warning(f"[query-keywords] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        # We only extract low_level_keywords to use as seed nodes,
        # purposefully discarding high_level_keywords which make poor seed nodes.
        data = data.get("low_level_keywords", [])
    if not data:
        logger.warning(
            f"[query-keywords] WARNING: empty low_level_keywords in response: {repr(raw[:300])}"
        )
    return _dedupe([k.strip() for k in data if isinstance(k, str) and k.strip()])


def _dedupe(items: list[str]) -> list[str]:
    """Drop case-insensitive duplicates while preserving first-seen order.

    Args:
        items: keyword strings, possibly with duplicates.

    Returns:
        New list with the first occurrence of each (case-folded) keyword kept.
    """
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _strip_fences(raw: str) -> str:
    """Remove markdown code fences so the content can be parsed as JSON.

    Args:
        raw: raw string that may contain markdown code fences (```json ... ```).

    Returns:
        String with code fences removed and whitespace stripped.
    """
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()
