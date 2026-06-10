"""
openie_extraction.py
===================
Open Information Extraction (OpenIE) using LLM-based approach.
Implements sentence-level relationship extraction with retry logic and hallucination filtering.
"""

import json
import re
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.settings import settings
from src.logger import get_logger
from src.prompts import openie_prompts

logger = get_logger(__name__)

PRONOUNS = {
    "he", "she", "it", "they", "him", "her", "them", "we", "i",
    "his", "its", "their", "our", "my", "your", "hers", "theirs"
}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_openie(sentence: str, named_entities: list[str], client: OpenAI) -> list[list[str]]:
    """
    Runs sentence-level OpenIE using HippoRAG's OpenIE prompt.
    The named_entities list is passed alongside the sentence so the LLM can resolve
    pronouns (e.g. "He" → "Scott Derrickson") using the full paragraph context.
    Retries up to 3 times with exponential backoff on failure.    

    Args:
        sentence       : single sentence string to extract triples from
        named_entities : paragraph-level NER list passed as context
        client         : OpenAI-compatible client pointed at the LLM endpoint

    Returns:
        List of [subject, relation, object] triples extracted from the sentence.
        Returns empty list if the LLM call fails after retries.
    """
    ner_json = json.dumps(named_entities, separators=(",", ":"))
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": openie_prompts.SYSTEM_PROMPT},
            *openie_prompts.FEW_SHOT,
            {
                "role": "user",
                "content": openie_prompts.USER_TEMPLATE.format(
                    sentence=sentence,
                    named_entities=ner_json,
                ),
            },
        ],
        temperature=0,
        max_tokens=4096,
        response_format={"type": "json_object"},
    )
    return _parse_openie(response.choices[0].message.content.strip())


def _parse_openie(raw: str) -> list[list[str]]:
    """
    Parses the LLM's OpenIE response into a list of [subject, relation, object] triples.
    Handles both list-of-lists and list-of-dicts formats from the LLM.
    Triples that are not exactly 3 elements are silently dropped.
    Handles markdown code fences, empty responses, and malformed JSON gracefully.

    Args:
        raw: raw string response from the LLM

    Returns:
        List of [subject, relation, object] triples. Returns empty list on any parse failure.
    """
    if not raw:
        logger.warning("[openie] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"[openie] JSON parse failed: {e}")
        logger.warning(f"[openie] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        keys = list(data.keys())
        if "triples" not in data:
            logger.warning(f"[openie] WARNING: missing 'triples' key. Keys found: {keys}")
        elif not data["triples"]:
            logger.warning(f"[openie] WARNING: empty 'triples' list. Other keys: {[k for k in keys if k != 'triples']}")
        data = data.get("triples", [])
    triples = []
    for item in data:
        if isinstance(item, list) and len(item) == 3:
            s, r, o = [str(x).strip() for x in item]
            if s and r and o:
                triples.append([s, r, o])
        elif isinstance(item, dict):
            s = item.get("subject", item.get("s", "")).strip()
            r = item.get("relation", item.get("r", item.get("p", ""))).strip()
            o = item.get("object",  item.get("o", "")).strip()
            if s and r and o:
                triples.append([s, r, o])
    if not triples:
        logger.warning(f"[openie] WARNING: zero triples parsed from: {repr(raw[:300])}")
    return triples


def filter_hallucinated_triples(
    triples: list[list[str]],
    sentence: str,
) -> list[list[str]]:
    """
    Removes triples where the object does not appear literally in the sentence,
    which indicates the LLM hallucinated facts from the NER context list rather
    than extracting them from the sentence itself.

    Subject validation is relaxed: if the sentence contains a pronoun, the subject
    is allowed to be a resolved entity name (e.g. "He" → "Scott Derrickson") even
    if it doesn't appear literally in the sentence. This is expected and correct
    behaviour from the pronoun resolution instruction in the OpenIE prompt.

    Object validation is strict: the object must always appear literally in the
    sentence since resolved pronoun objects are not expected.    

    Args:
        triples : list of [subject, relation, object] triples from extract_openie
        sentence: the original sentence the triples were extracted from

    Returns:
        Filtered list of [subject, relation, object] triples grounded in the sentence.
    """
    sentence_norm = _normalize(sentence)
    filtered = []
    for s, r, o in triples:
        s_norm = _normalize(s)
        o_norm = _normalize(o)

        s_in_sentence = s_norm in sentence_norm
        o_in_sentence = o_norm in sentence_norm

        s_is_pronoun_in_sentence = any(
            _normalize(w) in PRONOUNS
            for w in sentence.split()
        )

        s_valid = s_in_sentence or s_is_pronoun_in_sentence
        o_valid = o_in_sentence

        if s_valid and o_valid:
            filtered.append([s, r, o])
    return filtered


def _normalize(text: str) -> str:
    """
    Replaces unicode quotes and dashes with spaces, lowercases the string,
    and strips all remaining punctuation. Used for substring matching in
    the hallucination filter.    

    Args:
        text: raw string to normalize

    Returns:
        Normalized lowercase string with punctuation removed.
    """
    text = text.replace('\u201c', ' ').replace('\u201d', ' ')
    text = text.replace('\u2018', ' ').replace('\u2019', ' ')
    text = text.replace('\u2013', ' ').replace('\u2014', ' ')
    return re.sub(r'[^\w\s]', ' ', text.lower()).strip()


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
