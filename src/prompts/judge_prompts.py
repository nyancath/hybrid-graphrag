"""
judge_prompts.py
================
Prompt definition for the pairwise LLM-as-judge answer-quality evaluation.

Reproduces the PathRAG methodology verbatim: the judge is shown two answers to
the same question and picks a winner on each of five dimensions —
Comprehensiveness, Diversity, Logicality, Coherence, Relevance. Aggregate win
rates (the % of questions a method is preferred per dimension) are computed
downstream.

The entire PathRAG prompt is kept as a single template (:data:`PROMPT_TEMPLATE`)
and sent as one user message, unchanged except for the ``{query}``,
``{answer1}`` and ``{answer2}`` fields.
"""

# ── Pairwise judge prompt (verbatim PathRAG) ────────────────────────────────────
PROMPT_TEMPLATE = """\
You will evaluate two answers to the same question based on five criteria: **Comprehensiveness**, **Diversity**, **logicality**, **Coherence**, **Relevance**.

- **Comprehensiveness**: How much detail does the answer provide to cover all aspects and details of the question?
- **Diversity**: How varied and rich is the answer in providing different perspectives and insights on the question?
- **logicality**: How logically does the answer respond to all parts of the question?
- **Coherence**: How well does the answer maintain internal logical connections between its parts, ensuring a smooth and consistent structure?
- **Relevance**: How relevant is the answer to the question, staying focused and addressing the intended topic or issue?

For each criterion, choose the better answer (either Answer 1 or Answer 2) and explain why.

Here is the question:
{query}

Here are the two answers:
**Answer 1:**
{answer1}

**Answer 2:**
{answer2}

Evaluate both answers using the five criteria listed above and provide detailed explanations for each criterion.

Output your evaluation in the following JSON format:
{{
  "Comprehensiveness": {{
    "Winner": "[Answer 1 or Answer 2]",
    "Explanation": "[Provide explanation here]"
  }},
  "Diversity": {{
    "Winner": "[Answer 1 or Answer 2]",
    "Explanation": "[Provide explanation here]"
  }},
  "logicality": {{
    "Winner": "[Answer 1 or Answer 2]",
    "Explanation": "[Provide explanation here]"
  }},
  "Coherence": {{
    "Winner": "[Answer 1 or Answer 2]",
    "Explanation": "[Provide explanation here]"
  }},
  "Relevance": {{
    "Winner": "[Answer 1 or Answer 2]",
    "Explanation": "[Provide explanation here]"
  }}
}}\
"""
