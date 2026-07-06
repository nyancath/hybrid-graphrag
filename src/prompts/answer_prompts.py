"""
answer_prompts.py
=================
Prompt definitions for answer-generation.
"""

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """
    You are a question-answering reader for a multi-hop QA system.
    You are given a question and a set of reasoning paths retrieved from a \
    knowledge graph. Each path is a chain of factual triples of the form \
    'Entity --relation--> Entity --relation--> Entity'.
    Answer the question using ONLY the information in the reasoning paths. Do \
    not rely on outside knowledge. Keep the answer as short as possible — a \
    single entity, phrase, number, or 'yes'/'no' — as expected for HotpotQA. 
    If the reasoning paths do not contain enough information to answer, set \
    the answer to 'insufficient information'.
    'Respond with a JSON object of the form '
    '{"answer": "<concise answer>", "rationale": "<one or two short sentences>"}.'
"""

# ── User template ──────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Question:
{question}

Reasoning paths:
{paths}
"""

# ── Few-shot examples ──────────────────────────────────────────────────────────
FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Question:\n"
            "What country is the element that Marie Curie discovered named after?\n\n"
            "Reasoning paths:\n"
            "1. Marie Curie --discovered--> Polonium --named after--> Poland\n"
            "2. Marie Curie --discovered--> Radium --exhibits--> Radioactivity"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"answer": "Poland", "rationale": "Marie Curie discovered polonium, '
            'which is named after Poland."}'
        ),
    },
]
