"""
utils.py
========
Shared utility helpers used across extraction and generation modules.
"""

import re


def strip_fences(raw: str) -> str:
    """Remove markdown code fences from LLM output so the content can be parsed as JSON.

    Args:
        raw: raw string that may contain markdown code fences (```json ... ```)

    Returns:
        String with code fences removed and whitespace stripped.
    """
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()
