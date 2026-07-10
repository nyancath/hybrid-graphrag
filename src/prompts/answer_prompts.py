"""
answer_prompts.py
=================
Prompt definitions for answer-generation.
"""

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
---Role---

You are a helpful assistant responding to questions about documents provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the reasoning paths appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.


---Target response length and format---

A JSON object of the form {"answer": "<concise answer>", "rationale": "<one or two short sentences>"}.
Keep the answer as short as possible — a single entity, phrase, number, or "yes"/"no" — as expected for HotpotQA.\

Add sections and commentary to the response as appropriate for the length and format.
"""

# ── User template ──────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
---Reasoning paths---

{paths}

---Question---

{question}\
"""

# ── Few-shot examples ──────────────────────────────────────────────────────────
FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "---Reasoning paths---\n\n"
            "1. Marie Curie --discovered--> Polonium --named after--> Poland\n"
            "2. Marie Curie --discovered--> Radium --exhibits--> Radioactivity\n\n"
            "---Question---\n\n"
            "What country is the element that Marie Curie discovered named after?"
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
