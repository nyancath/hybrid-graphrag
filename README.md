# Hybrid GraphRAG

A retrieval system for multi-hop question answering over HotpotQA, built around a phrase-level knowledge graph. Queries are answered by extracting explicit reasoning paths from the graph rather than retrieving raw passages.

---

## Table of Contents

- [Setup](#setup)
- [Pipeline Overview](#pipeline-overview)
- [Step 1 — Load HotpotQA](#step-1--load-hotpotqa)
- [Step 2 — Extract Triples (OpenIE)](#step-2--extract-triples-openie)
- [Step 3 — Build the Knowledge Graph](#step-3--build-the-knowledge-graph)
- [Loading the Graph](#loading-the-graph)
- [Configuration](#configuration)
- [Design Decisions](#design-decisions)
- [Known Limitations](#known-limitations)

---

## Setup

### 1. Install dependencies

```bash
uv sync
```

### 2. Start inference servers
> vLLM requires an NVIDIA GPU with CUDA and only runs on Linux. On Windows, use WSL2 (Windows Subsystem for Linux) to run vLLM — WSL2 supports NVIDIA GPU passthrough and shares localhost with Windows so the pipeline connects normally. If you don't have an NVIDIA GPU, use Ollama instead — it works on CPU, Windows, and Mac. The rest of the setup is identical either way, just point LLM_BASE_URL and EMBED_BASE_URL to the correct endpoint in .env.
In two separate terminals, serve the LLM and embedding model using vLLM:

```bash
# Terminal 1 — LLM for NER + OpenIE extraction
vllm serve <your-llm-model> --port 8000

# Terminal 2 — Embedding model for synonym edges
vllm serve <your-embed-model> --port 8001 --task embed
```

Keep both terminals running before executing any pipeline step.

### 3. Configure `.env`

Copy `.env.example` to `.env` and update the values to match your served models:

```env
LLM_MODEL=<your-llm-model>
LLM_BASE_URL=http://localhost:8000/v1

EMBED_MODEL=<your-embed-model>
EMBED_BASE_URL=http://localhost:8001/v1

SYNONYM_THRESHOLD=0.8
```

---

## Pipeline Overview

```
HotpotQA (raw)
      │
      ▼
load-hotpotqa                    → data/hotpotqa/processed/
      │
      ▼
run-extractor --split tuning     → data/hotpotqa/triples/triples_tuning.jsonl
      │
      ▼
build-graph --split tuning       → data/hotpotqa/graph/graph_tuning.pkl
```

All three steps must be run in order. Each step reads from the previous step's output.
Data is shared across all layers via `data/hotpotqa/` at project root (not nested in code).

---

## Step 1 — Load HotpotQA

**Module:** `src/loaders/`
**Script:** `hotpotqa_loader.py`
**Entry point:** `load-hotpotqa`

Downloads the HotpotQA distractor validation set (7,405 questions) from HuggingFace
and saves two processed splits:

| File | Contents |
|---|---|
| `questions_200.json` | First 200 questions — used for hyperparameter tuning |
| `questions_full.json` | All 7,405 questions — used for final evaluation |
| `supporting_facts_lookup.json` | Maps each question ID to its gold supporting `(title, sent_idx)` pairs |

```bash
# first time
load-hotpotqa

# preview first 3 samples
load-hotpotqa --preview

# re-download and overwrite
load-hotpotqa --force
```

### What is a supporting fact?

HotpotQA annotates each question with the exact sentences needed to answer it:

```json
"supporting_facts": {
  "title":   ["Scott Derrickson", "Ed Wood"],
  "sent_id": [0,                  0        ]
}
```

This means sentence 0 of "Scott Derrickson" AND sentence 0 of "Ed Wood" are the gold
relevant sentences for this question. This is used in Step 2 to tag each extracted
triple with `is_supporting`, which determines whether a node gets a `question_id`
attributed to it.

---

## Step 2 — Extract Triples (OpenIE)

**Module:** `src/extraction/`
**Script:** `openie_extractor.py` (orchestrates `ner_extractor.py` + `openie_extraction.py`)
**Entry point:** `run-extractor`

Extracts `(subject, relation, object)` triples from HotpotQA context paragraphs using
a two-step LLM pipeline. Outputs one JSONL record per sentence.

```bash
run-extractor --split tuning          # 200 questions
run-extractor --split full            # all 7405 questions
run-extractor --samples 10   # quick test (10 questions)
```

### Two-step extraction

**Step 1 — Paragraph-level NER**

Runs once per paragraph (title + all sentences joined). Extracts all named entities
from the full paragraph context.

```
Input  : "Scott Derrickson (born July 16, 1966) is an American director..."
Output : ["Scott Derrickson", "July 16", "1966", "Los Angeles", "Doctor Strange", ...]
```

**Step 2 — Sentence-level OpenIE**

Runs once per sentence. Passes the sentence AND the paragraph-level NER list to the LLM.
The NER list provides context for ambiguity help like pronouns etc.

```
Input  : sentence="He is best known for directing Sinister"
         named_entities=["Scott Derrickson", "Sinister", ...]
Output : [["Scott Derrickson", "directed", "Sinister"], ...]
```

### Output record format

```jsonl
{
  "qid":           "5a8b57f25542995d1e6f1371",
  "title":         "Scott Derrickson",
  "sent_idx":      0,
  "is_supporting": true,
  "triples":       [["Scott Derrickson", "born on", "July 16"], ...]
}
```

| Field | Description |
|---|---|
| `qid` | HotpotQA question ID |
| `title` | Article title of the paragraph |
| `sent_idx` | Sentence index within the paragraph (0-based) |
| `is_supporting` | True if `(title, sent_idx)` is in `supporting_facts` for this question |
| `triples` | List of `[subject, relation, object]` triples from this sentence only |

### Hallucination filter

Because OpenIE runs at sentence level but receives a paragraph-level NER list, the LLM
sometimes generates triples using entities that don't appear in the current sentence.
A pronoun-aware substring filter removes these:

- **Object must appear literally in the sentence** — objects are always new information being stated, resolved objects are not expected
- **Subject is allowed to be a resolved entity name** if the sentence contains a pronoun — e.g. "He" → "Scott Derrickson" is valid and expected behaviour from the prompt
- If the subject is not a pronoun resolution and also not in the sentence, the triple is dropped

---

## Step 3 — Build the Knowledge Graph

**Module:** `src/build_graph/`
**Script:** `graph_builder.py`
**Entry point:** `build-graph`

Consumes the JSONL triples and builds a phrase-level knowledge graph. Every entity node
carries a `question_ids` set for precision evaluation during retrieval.

```bash
build-graph --split tuning
build-graph --split full
build-graph --samples 10 
build-graph --samples 10 --save-json    # small test + human-readable output
```

### Graph structure

**Nodes** — one node per unique entity string

| Attribute | Type | Description |
|---|---|---|
| `question_ids` | `set[str]` | All question IDs for which this entity appeared in a supporting sentence |

**Edges** — two types

| `edge_type` | Direction | Description |
|---|---|---|
| `"relation"` | Directed | OpenIE triple relation, carries a `relation` string e.g. `"directed"` |
| `"synonym"` | Undirected (both directions stored) | Cosine similarity ≥ `SYNONYM_THRESHOLD` between entity embeddings |

### How `question_ids` is built

Only triples with `is_supporting=True` contribute a `qid` to node attributes:

```
triple from is_supporting=True  sentence → both subject and object get qid added
triple from is_supporting=False sentence → edges created, but NO qid added to nodes
```

This ensures `question_ids` reflects genuine relevance — not just co-occurrence in
any sentence of the paragraph.

### Synonym edges

All entity nodes are embedded and pairs with cosine similarity ≥ `SYNONYM_THRESHOLD`
get a bidirectional synonym edge. This allows the system to recognize that e.g.
`"USA"` and `"United States"` refer to the same entity.

### Node filtering

Triples are dropped during graph construction if either the subject or object is:
- An English stopword (via NLTK)
- A pronoun (`he`, `she`, `it`, `they`, etc.)

---

## Loading the Graph

```python
from pathlib import Path
from src.build_graph import load_graph

# Path is relative to current working directory (run from project root)
G = load_graph(Path("data/hotpotqa/graph/graph_tuning.pkl"))
```

`G` is a `nx.MultiDiGraph`. The node name string is the key — look up by entity name directly.

```python
# check if an entity exists
"Scott Derrickson" in G                              # True

# get question IDs this entity is relevant to
G.nodes["Scott Derrickson"]["question_ids"]          # {"5a8b57f2..."}

# check relevance to a specific question
qid = "5a8b57f25542995d1e6f1371"
qid in G.nodes["Scott Derrickson"]["question_ids"]   # True

# get all outgoing relation edges (for VGBS traversal)
[
    (v, d["relation"])
    for _, v, d in G.out_edges("Scott Derrickson", data=True)
    if d["edge_type"] == "relation"
]
# [("Doctor Strange", "directed"), ("July 16", "born on"), ...]

# get all synonym neighbours
[
    v
    for _, v, d in G.out_edges("Scott Derrickson", data=True)
    if d["edge_type"] == "synonym"
]

# graph stats
G.number_of_nodes()
G.number_of_edges()
```

---

## Configuration

All settings live in `.env` and are loaded via `settings.py`:

| Variable | Description |
|---|---|
| `LLM_MODEL` | Model used for NER + OpenIE extraction |
| `LLM_BASE_URL` | Endpoint for the LLM |
| `EMBED_MODEL` | Model used for node embeddings |
| `EMBED_BASE_URL` | Endpoint for the embedding model |
| `SYNONYM_THRESHOLD` | Cosine similarity cutoff for synonym edges |

---

## Design Decisions

| Aspect | Decision | Reason |
|---|---|---|
| NER granularity | Per paragraph | Full context improves pronoun resolution in OpenIE |
| OpenIE granularity | Per sentence | Needed to match `sent_idx` against `supporting_facts` |
| Graph node types | Phrase nodes only | Output is reasoning paths, not retrieved passages |
| Node attribute `question_ids[]` | Added to every node | Enables precision evaluation at node level during retrieval |
| Synonym threshold | 0.8 | Balances true synonyms against false positives |
| Hallucination filter | Pronoun-aware substring filter | Prevents NER context bleed into per-sentence OpenIE output |

---

## Known Limitations

- Extraction quality directly affects graph quality — malformed triples are dropped but valid triples may also be lost due to the hallucination filter
- Synonym edge accuracy depends on the embedding model — very short or generic phrases may produce false positive synonym edges; threshold can be raised in `.env` if needed
- The full 7,405 question run is compute-intensive — expect multi-hour runtime depending on inference speed