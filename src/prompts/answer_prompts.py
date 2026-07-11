"""
answer_prompts.py
=================
Prompt definitions for answer-generation.
"""

# ── System prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
---Role---

You are a helpful assistant responding to questions about data in the reasoning paths provided.


---Goal---

Generate a response of the target length and format that responds to the user's question, summarizing all information in the reasoning paths appropriate for the response length and format, and incorporating any relevant general knowledge.
If you don't know the answer, just say so. Do not make anything up.
Do not include information where the supporting evidence for it is not provided.


---Target response length and format---

Paragraphs. Add sections and commentary to the response as appropriate for the length and format. Style the response in markdown.\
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
            "## Marie Curie's Discovery and Its National Connection\n\n"
            "Marie Curie discovered **Polonium**, an element she named in honor of her homeland. "
            "Polonium is named after **Poland**, reflecting Curie's deep patriotic connection to "
            "her country of origin at a time when Poland was not recognized as an independent nation.\n\n"
            "Curie also discovered **Radium**, another radioactive element, which exhibits "
            "strong radioactivity. Both discoveries were groundbreaking contributions to the "
            "field of nuclear physics and chemistry."
        ),
    },
]
