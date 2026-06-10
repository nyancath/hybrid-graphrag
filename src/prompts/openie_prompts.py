"""
openie_prompts.py
=================
Prompt definitions for Open Information Extraction (OpenIE) - relationship extraction.
Uses HippoRAG's sentence-level OpenIE prompt with few-shot examples.
"""

import json

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
Your task is to construct an RDF (Resource Description Framework) graph from the given sentence \
and a list of named entities already extracted from the surrounding paragraph.
Respond with a JSON object containing exactly one key, "triples", whose value is a list of \
[subject, relation, object] arrays representing relationships expressed in the sentence.
Do not include any other top-level keys.
Pay attention to the following requirements:
- Each triple should contain at least one, but preferably two, of the named entities in the list.
- Extract every relationship that is stated in the sentence, even if only one named entity is \
involved — do not return an empty list when the sentence clearly expresses a relationship.
- Clearly resolve pronouns to their specific names to maintain clarity.
- If a subject or object is a pronoun (he, she, it, they, him, her, etc.), replace it with the \
most appropriate named entity from the provided named entity list."""

# ── User template ──────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Extract triples from the sentence below. Use the named entity list only as context \
for pronoun resolution.
Sentence:
{sentence}
named_entities: {named_entities}
Respond with a JSON object of the form {{"triples": [[subject, relation, object], ...]}}."""

# ── Few-shot examples ──────────────────────────────────────────────────────────
# Sentence-level demonstrations so the model emits triples for a single sentence
# given the paragraph's NER list as context, rather than trying to reproduce
# whole-paragraph extraction.
FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Extract triples from the sentence below. Use the named entity list only as context "
            "for pronoun resolution.\n"
            "Sentence:\n"
            "Radio City is India's first private FM radio station and was started on 3 July 2001.\n"
            'named_entities: ["Radio City", "India", "3 July 2001", "Hindi", "English", "May 2008", "PlanetRadiocity.com"]\n'
            'Respond with a JSON object of the form {"triples": [[subject, relation, object], ...]}.'
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "triples": [
                ["Radio City", "located in", "India"],
                ["Radio City", "is", "private FM radio station"],
                ["Radio City", "started on", "3 July 2001"],
            ]
        }, separators=(",", ":")),
    },
    {
        "role": "user",
        "content": (
            "Extract triples from the sentence below. Use the named entity list only as context "
            "for pronoun resolution.\n"
            "Sentence:\n"
            "He directed the film alongside Scott Derrickson.\n"
            'named_entities: ["C. Robert Cargill", "Scott Derrickson", "Sinister"]\n'
            'Respond with a JSON object of the form {"triples": [[subject, relation, object], ...]}.'
        ),
    },
    {
        "role": "assistant",
        "content": json.dumps({
            "triples": [
                ["C. Robert Cargill", "directed film alongside", "Scott Derrickson"],
            ]
        }, separators=(",", ":")),
    },
]
