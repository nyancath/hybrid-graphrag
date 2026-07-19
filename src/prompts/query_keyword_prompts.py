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
You extract the anchor terms a multi-hop question must be looked up by.

---Goal---
Keywords are matched against nodes of a knowledge graph built by open information extraction
over encyclopedia text. Nodes are entities as they appear in prose: people, works, places,
organizations, dates. Name the entities the question is *about*, so the lookup starts in the
right neighbourhood.

---Instructions---
- Copy named entities EXACTLY as written in the query — same spelling, same casing, no
  expansion, no reordering. "Scott Derrickson", not "Derrickson, Scott".
- Prefer proper nouns. They anchor precisely; generic nouns match thousands of unrelated
  nodes and drown the signal.
- Bridge questions describe an unnamed entity via a named one. Extract the named one — the
  unnamed one is the answer, and seeding the answer is impossible.
- Only when the query names NO entity at all, fall back to its most distinctive descriptive
  phrases — the rare, specific ones. Never generic frame words like "series", "first person",
  "companion", "book", or "film".
- Output 2-5 keywords. Fewer precise anchors beat more vague ones.
- Output JSON with a single key "low_level_keywords".\
"""

# ── User template ────────────────────────────────────────────────────────────
USER_TEMPLATE = """\
Query:
{query}
"""

# ── Few-shot examples ────────────────────────────────────────────────────────
FEW_SHOT = [
    # Comparison: both entities named — take both verbatim, nothing else.
    {
        "role": "user",
        "content": 'Query: "Were Scott Derrickson and Ed Wood the same nationality?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["Scott Derrickson", "Ed Wood"]\n}'
    },
    # Bridge: the film is named, the director is the answer. Seed the film.
    {
        "role": "user",
        "content": 'Query: "What government position was held by the woman who portrayed '
                   'Corliss Archer in the film Kiss and Tell?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["Corliss Archer", "Kiss and Tell"]\n}'
    },
    # No named entity anywhere: fall back to the rare descriptors only.
    # "series", "first person" and "companion books" are frame words — omitted.
    {
        "role": "user",
        "content": 'Query: "What science fantasy young adult series, told in first person, has '
                   'a set of companion books narrating the stories of enslaved worlds and alien species?"'
    },
    {
        "role": "assistant",
        "content": '{\n  "low_level_keywords": ["enslaved worlds", "alien species", '
                   '"science fantasy"]\n}'
    },
]
