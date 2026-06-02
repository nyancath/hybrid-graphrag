"""
openie_prompts.py
=================
Prompt definitions for Open Information Extraction (OpenIE) - relationship extraction.
Uses HippoRAG's sentence-level OpenIE prompt with few-shot examples.
"""

import json

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
Your task is to construct an RDF (Resource Description Framework) graph from the given passages \
and named entity lists.
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph.
Pay attention to the following requirements:
- Each triple should contain at least one, but preferably two, of the named entities in the list \
for each passage.
- Clearly resolve pronouns to their specific names to maintain clarity.
- If a subject or object is a pronoun (he, she, it, they, him, her, etc.), replace it with the \
most appropriate named entity from the provided named entity list.
Convert the paragraph into a JSON dict, it has a named entity list and a triple list."""

# ── User template ──────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Convert the paragraph into a JSON dict, it has a named entity list and a triple list.
Paragraph:
{sentence}
["named_entities": {named_entities}]"""

# ── Few-shot examples ──────────────────────────────────────────────────────────
FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Convert the paragraph into a JSON dict, it has a named entity list and a triple list.\n"
            "Paragraph:\n```\nRadio City\n"
            "Radio City is India's first private FM radio station and was started on 3 July 2001. "
            "It plays Hindi, English and regional songs. Radio City recently forayed into New Media "
            "in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music "
            "related news, videos, songs, and other music-related features.\n```\n"
            '["named_entities": ["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]]'
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "triples": [
                ["Radio City", "located in", "India"],
                ["Radio City", "is", "private FM radio station"],
                ["Radio City", "started on", "3 July 2001"],
                ["Radio City", "plays songs in", "Hindi"],
                ["Radio City", "plays songs in", "English"],
                ["Radio City", "forayed into", "New Media"],
                ["Radio City", "launched", "PlanetRadiocity.com"],
                ["PlanetRadiocity.com", "launched in", "May 2008"],
                ["PlanetRadiocity.com", "is", "music portal"],
                ["PlanetRadiocity.com", "offers", "news"],
                ["PlanetRadiocity.com", "offers", "videos"],
                ["PlanetRadiocity.com", "offers", "songs"],
            ]
        }, separators=(",", ":")),
    },
]
