"""
ner_prompts.py
==============
Prompt definitions for Named Entity Recognition (NER) extraction.
Uses HippoRAG's paragraph-level NER prompt with few-shot examples.
"""

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "Your task is to extract named entities from the given paragraph.\n"
    "Respond with a JSON list of entities."
)

# ── User template ──────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Paragraph:
{passage}
"""

# ── Few-shot examples ──────────────────────────────────────────────────────────
FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Paragraph:\n```\nRadio City\n"
            "Radio City is India's first private FM radio station and was started on 3 July 2001. "
            "It plays Hindi, English and regional songs. Radio City recently forayed into New Media "
            "in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music "
            "related news, videos, songs, and other music-related features.\n```"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"named_entities": ["Radio City", "India", "3 July 2001", '
            '"Hindi", "English", "May 2008", "PlanetRadiocity.com"]}'
        ),
    },
]
