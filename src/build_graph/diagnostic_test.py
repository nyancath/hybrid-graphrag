"""
Labeling Coverage Diagnostic for HotpotQA
==========================================
Measures how well question_ids labels cover ground truth relevance,
and how much alias/synonym variation exists across questions.

Run:
    pip install datasets sentence-transformers networkx
    python labeling_coverage_diagnostic.py

On first run it downloads HotpotQA validation set (~50MB).
Set SAMPLE_SIZE to control how many questions to analyze.
"""

import re
import json
from collections import defaultdict

# ── Config ────────────────────────────────────────────────────────────────────
SAMPLE_SIZE   = 200    # questions to analyze
SIM_THRESHOLD = 0.80   # HippoRAG default τ
USE_MOCK      = False   # set True to run on built-in mock data (no downloads)
# ─────────────────────────────────────────────────────────────────────────────


# ── Mock data (for quick local testing without downloads) ─────────────────────
MOCK_DATA = [
    {
        "id": "q0",
        "question": "Where was Albert Einstein born?",
        "supporting_facts": {
            "title":          ["Albert Einstein", "Albert Einstein"],
            "sent_id":        [0, 1]
        },
        "context": {
            "title": ["Albert Einstein", "Germany"],
            "sentences": [
                ["Albert Einstein was a theoretical physicist.",
                 "Einstein was born in Ulm, Germany."],
                ["Germany is a country in central Europe.",
                 "The country has a long scientific tradition."]
            ]
        }
    },
    {
        "id": "q1",
        "question": "What is the capital of the United States?",
        "supporting_facts": {
            "title":   ["United States"],
            "sent_id": [0]
        },
        "context": {
            "title": ["United States", "Washington D.C."],
            "sentences": [
                ["America is a federal republic with 50 states.",   # 'America' alias
                 "The capital of the United States is Washington D.C."],
                ["Washington D.C. is located on the East Coast.",
                 "It was established as the capital in 1790."]
            ]
        }
    },
    {
        "id": "q2",
        "question": "Who founded Apple Inc.?",
        "supporting_facts": {
            "title":   ["Apple Inc.", "Steve Jobs"],
            "sent_id": [0, 0]
        },
        "context": {
            "title": ["Apple Inc.", "Steve Jobs"],
            "sentences": [
                ["Apple was co-founded by Steve Jobs, Steve Wozniak, and Ronald Wayne.",
                 "The company is headquartered in Cupertino, California."],
                ["Steve Jobs was an American entrepreneur.",
                 "Jobs was known for his role at Apple."]   # 'Jobs' alias
            ]
        }
    }
]
# ─────────────────────────────────────────────────────────────────────────────


def load_hotpotqa(sample_size: int):
    """Load HotpotQA distractor validation set from HuggingFace."""
    try:
        from datasets import load_dataset
        print(f"Loading HotpotQA (distractor, validation, first {sample_size})...")
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor",
                          split=f"validation[:{sample_size}]")
        return list(ds)
    except Exception as e:
        print(f"Could not load dataset: {e}")
        print("Falling back to mock data. Set USE_MOCK=True to suppress this warning.")
        return MOCK_DATA


def simple_tokenize(text: str) -> set:
    """Lowercase word tokenization — no external deps."""
    return set(re.findall(r'\b[a-z]{2,}\b', text.lower()))


def extract_nodes_from_sentence(sentence: str) -> list[str]:
    """
    Lightweight noun-phrase proxy without SpaCy/OpenIE.
    Splits on punctuation and takes multi-word capitalised chunks.
    Good enough for the diagnostic; replace with real OpenIE in production.
    """
    # Grab capitalised runs (likely named entities / noun phrases)
    chunks = re.findall(r'(?:[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', sentence)
    # Also grab all individual words as fallback
    words  = re.findall(r'\b[A-Za-z]{3,}\b', sentence)
    nodes  = list({c.strip() for c in chunks if len(c.strip()) > 2})
    if not nodes:
        nodes = list({w for w in words if w[0].isupper()})
    return nodes


def build_graph(samples: list) -> tuple[dict, dict]:
    """
    Build node → question_ids map from supporting facts.

    Returns:
        nodes        : {node_text: set(question_ids)}  — exact match labeled nodes
        all_nodes    : {node_text: set(question_ids)}  — all nodes seen (labeled + unlabeled)
    """
    supporting_nodes: dict[str, set] = defaultdict(set)   # labeled by supporting facts
    all_nodes:        dict[str, set] = defaultdict(set)   # every extracted node

    for sample in samples:
        q_id    = sample["id"]
        sf_titles   = sample["supporting_facts"]["title"]
        sf_sent_ids = sample["supporting_facts"]["sent_id"]

        ctx_titles    = sample["context"]["title"]
        ctx_sentences = sample["context"]["sentences"]

        # Build lookup: title → sentences
        title_to_sents = {t: s for t, s in zip(ctx_titles, ctx_sentences)}

        # Collect supporting fact sentences for this question
        sf_sentences: set[str] = set()
        for title, sent_id in zip(sf_titles, sf_sent_ids):
            if title in title_to_sents:
                sents = title_to_sents[title]
                if sent_id < len(sents):
                    sf_sentences.add(sents[sent_id])

        # Extract nodes from ALL context sentences
        for sents in ctx_sentences:
            for sent in sents:
                for node in extract_nodes_from_sentence(sent):
                    all_nodes[node].add(q_id)
                    if sent in sf_sentences:
                        supporting_nodes[node].add(q_id)

    return supporting_nodes, all_nodes


def cosine_sim(a, b) -> float:
    """Pure-python cosine similarity on token overlap (no sentence-transformers needed)."""
    tokens_a = simple_tokenize(a)
    tokens_b = simple_tokenize(b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    return len(intersection) / ((len(tokens_a) ** 0.5) * (len(tokens_b) ** 0.5))


def find_synonym_pairs(nodes: list[str], threshold: float) -> list[tuple]:
    """
    O(n²) synonym detection using token overlap as a cheap embedding proxy.
    Fine for diagnostics; replace with real embeddings in production.
    """
    pairs = []
    node_list = list(nodes)
    for i in range(len(node_list)):
        for j in range(i + 1, len(node_list)):
            sim = cosine_sim(node_list[i], node_list[j])
            if sim >= threshold:
                pairs.append((node_list[i], node_list[j], round(sim, 3)))
    return pairs


def propagate_question_ids(supporting_nodes: dict, synonym_pairs: list) -> dict:
    """
    Union question_ids across synonym-connected components.
    Returns updated supporting_nodes with propagated labels.
    """
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(supporting_nodes.keys())
    for a, b, _ in synonym_pairs:
        if a in supporting_nodes and b in supporting_nodes:
            G.add_edge(a, b)

    propagated = {n: set(ids) for n, ids in supporting_nodes.items()}
    for component in nx.connected_components(G):
        merged = set()
        for node in component:
            merged |= propagated.get(node, set())
        for node in component:
            propagated[node] = merged

    return propagated


def run_diagnostic(samples: list, threshold: float = SIM_THRESHOLD):
    print(f"\n{'='*60}")
    print(f"  Labeling Coverage Diagnostic")
    print(f"  Questions: {len(samples)} | Synonym threshold τ: {threshold}")
    print(f"{'='*60}\n")

    # 1. Build graph
    supporting_nodes, all_nodes = build_graph(samples)
    total_nodes     = len(all_nodes)
    labeled_nodes   = len(supporting_nodes)

    print(f"[Graph Stats]")
    print(f"  Total unique nodes extracted : {total_nodes}")
    print(f"  Nodes labeled via supp. facts: {labeled_nodes} "
          f"({labeled_nodes/total_nodes*100:.1f}%)")

    # 2. Synonym detection
    print(f"\n[Synonym Detection] (threshold τ={threshold})")
    synonym_pairs = find_synonym_pairs(list(supporting_nodes.keys()), threshold)
    print(f"  Synonym pairs found          : {len(synonym_pairs)}")
    if synonym_pairs:
        print(f"  Sample pairs:")
        for a, b, sim in synonym_pairs[:5]:
            print(f"    '{a}' ↔ '{b}'  (sim={sim})")

    # 3. Propagate question_ids through synonym edges
    propagated = propagate_question_ids(supporting_nodes, synonym_pairs)
    ids_gained = sum(
        1 for n in supporting_nodes
        if propagated[n] != supporting_nodes[n]
    )
    print(f"  Nodes gaining new q_ids after propagation: {ids_gained}")

    # 4. Cross-question alias analysis
    print(f"\n[Cross-Question Alias Risk]")
    # Find nodes with very similar text but different question_ids sets
    risky_pairs = [
        (a, b, sim)
        for a, b, sim in find_synonym_pairs(list(supporting_nodes.keys()), 0.5)
        if supporting_nodes[a] != supporting_nodes[b] and sim < threshold
    ]
    print(f"  Potentially aliased nodes with SPLIT question_ids")
    print(f"  (similar but below τ, so NOT linked by synonym edge): {len(risky_pairs)}")
    if risky_pairs:
        print(f"  Sample risky pairs:")
        for a, b, sim in risky_pairs[:5]:
            qa = supporting_nodes[a]
            qb = supporting_nodes[b]
            print(f"    '{a}' (q_ids={qa}) ↔ '{b}' (q_ids={qb})  sim={sim}")

    # 5. Labeling coverage rate
    # For each question, check what % of its supporting nodes got labeled
    q_coverage = defaultdict(lambda: {"labeled": 0, "total": 0})
    for sample in samples:
        q_id = sample["id"]
        sf_titles   = sample["supporting_facts"]["title"]
        sf_sent_ids = sample["supporting_facts"]["sent_id"]
        ctx_titles    = sample["context"]["title"]
        ctx_sentences = sample["context"]["sentences"]
        title_to_sents = {t: s for t, s in zip(ctx_titles, ctx_sentences)}

        for title, sent_id in zip(sf_titles, sf_sent_ids):
            if title in title_to_sents:
                sents = title_to_sents[title]
                if sent_id < len(sents):
                    sent = sents[sent_id]
                    for node in extract_nodes_from_sentence(sent):
                        q_coverage[q_id]["total"] += 1
                        if q_id in supporting_nodes.get(node, set()):
                            q_coverage[q_id]["labeled"] += 1

    coverages = [
        v["labeled"] / v["total"]
        for v in q_coverage.values()
        if v["total"] > 0
    ]
    avg_coverage = sum(coverages) / len(coverages) if coverages else 0
    low_coverage = [c for c in coverages if c < 0.8]

    print(f"\n[Per-Question Labeling Coverage]")
    print(f"  Average coverage             : {avg_coverage*100:.1f}%")
    print(f"  Questions with coverage < 80%: {len(low_coverage)} "
          f"({len(low_coverage)/len(coverages)*100:.1f}%)")

    # 6. Verdict
    print(f"\n[Verdict]")
    if avg_coverage >= 0.95:
        print("  ✅ Labeling coverage is high (≥95%). Precision metric is reliable.")
    elif avg_coverage >= 0.85:
        print("  ⚠️  Moderate coverage (85–95%). Some alias misses — consider lowering τ.")
    else:
        print("  ❌ Low coverage (<85%). Alias problem is significant — address before trusting precision scores.")

    if len(risky_pairs) > 10:
        print(f"  ⚠️  {len(risky_pairs)} risky alias pairs found below τ. "
              f"Consider lowering τ from {threshold} to {threshold - 0.05:.2f}.")

    print(f"\n{'='*60}\n")

    return {
        "total_nodes": total_nodes,
        "labeled_nodes": labeled_nodes,
        "synonym_pairs": len(synonym_pairs),
        "risky_alias_pairs": len(risky_pairs),
        "avg_labeling_coverage": round(avg_coverage, 4),
        "questions_below_80pct": len(low_coverage)
    }


if __name__ == "__main__":
    import networkx  # just to validate it's installed

    if USE_MOCK:
        print("Using mock data.")
        samples = MOCK_DATA
    else:
        samples = load_hotpotqa(SAMPLE_SIZE)

    results = run_diagnostic(samples, threshold=SIM_THRESHOLD)

    # Optionally sweep τ to find optimal threshold
    print("\n[τ Sweep] How does threshold affect synonym pairs found?")
    _, all_nodes = build_graph(samples)
    labeled, _ = build_graph(samples)
    node_keys = list(labeled.keys())
    for tau in [0.6, 0.7, 0.75, 0.8, 0.85, 0.9]:
        pairs = find_synonym_pairs(node_keys, tau)
        print(f"  τ={tau} → {len(pairs)} synonym pairs")

    # Save results
    with open("coverage_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to coverage_results.json")