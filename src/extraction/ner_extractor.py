"""
ner_extractor.py
================
Named Entity Recognition (NER) extraction using LLM-based approach.
Implements paragraph-level entity extraction with retry logic.
"""

import json
import re
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.settings import settings
from src.logger import get_logger
from src.prompts import ner_prompts

logger = get_logger(__name__)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_ner(passage: str, client: OpenAI) -> list[str]:
    """
    Runs paragraph-level Named Entity Recognition using HippoRAG's NER prompt.
    Sends a one-shot prompt to the LLM and parses the JSON response.
    Retries up to 3 times with exponential backoff on failure.    

    Args:
        passage: full paragraph string (title + all sentences joined) to extract entities from
        client : OpenAI-compatible client pointed at the LLM endpoint

    Returns:
        List of named entity strings extracted from the paragraph.
        Returns empty list if the LLM call fails after retries.
    """
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": ner_prompts.SYSTEM_PROMPT},
            *ner_prompts.FEW_SHOT,
            {"role": "user", "content": ner_prompts.USER_TEMPLATE.format(passage=passage)},
        ],
        temperature=0,
        max_tokens=4096,
        response_format={"type": "json_object"},
    )
    return _parse_ner(response.choices[0].message.content.strip())


def _parse_ner(raw: str) -> list[str]:
    """
    Parses the LLM's NER response into a flat list of entity strings.
    Handles markdown code fences, empty responses, and malformed JSON gracefully.    

    Args:
        raw: raw string response from the LLM

    Returns:
        List of entity strings. Returns empty list on any parse failure.
    """
    if not raw:
        logger.warning("[ner] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"[ner] JSON parse failed: {e}")
        logger.warning(f"[ner] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        data = data.get("named_entities", [])
    if not data:
        logger.warning(f"[ner] WARNING: empty named_entities in response: {repr(raw[:300])}")
    return [e.strip() for e in data if isinstance(e, str) and e.strip()]


def _strip_fences(raw: str) -> str:
    """
    Removes markdown code fences from LLM output so the content can be parsed as JSON. 
      
    Args:
        raw: raw string that may contain markdown code fences (```json ... ```)

    Returns:
        String with code fences removed and whitespace stripped.
    """
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()
