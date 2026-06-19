"""
query_keyword_prompts.py
========================
Prompt definitions for query key-entity extraction (paper §III-A-1).

Given a natural-language question Q, the LLM returns the salient entities and
noun phrases K that seed-node retrieval embeds and matches against graph nodes
(Eq. 1). LightRAG-style: keep keywords concise and answer-bearing; drop question
words, verbs, and stopwords.
"""

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """\
You are a helpful assistant tasked with identifying low-level keywords in the user's query.

---Goal---
Given the query, list low-level keywords. Low-level keywords focus on specific entities, details, or concrete terms.

---Instructions---
- Output the keywords in JSON format.
- The JSON should have one key:
  - "low_level_keywords" for specific entities or details.\
"""

# ── User template ────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Query:
{query}
"""

# ── Few-shot examples ────────────────────────────────────────────────────────
FEW_SHOT = [
    {
        "role": "user",
        "content": 'Query: "How does international trade influence global economic stability?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["Trade agreements", "Tariffs", "Currency exchange", "Imports", "Exports"]\n}'
    },
    {
        "role": "user",
        "content": 'Query: "What are the environmental consequences of deforestation on biodiversity?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["Species extinction", "Habitat destruction", "Carbon emissions", "Rainforest", "Ecosystem"]\n}'
    },
    {
        "role": "user",
        "content": 'Query: "What is the role of education in reducing poverty?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["School access", "Literacy rates", "Job training", "Income inequality"]\n}'
    }
]
