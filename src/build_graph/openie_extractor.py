"""
openie_extractor.py
===================
Extracts (named_entities, triples) using HippoRAG's two-step prompts:
  1. NER    — run once per paragraph (title + all sentences joined)
  2. OpenIE — run once per sentence, but with paragraph-level NER as context

Each output record carries:
  - qid          : question id
  - title        : Wikipedia article title
  - sent_idx     : sentence index within that paragraph
  - is_supporting: True if (title, sent_idx) is in question's supporting_facts
  - named_entities: from paragraph-level NER
  - triples      : extracted from this sentence only

graph_builder uses is_supporting to decide whether to add qid to node.question_ids.

Usage:
    run-extractor --split tuning
    run-extractor --split full
    run-extractor --split tuning --samples 10
"""

import json
import argparse
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential

from src.settings import settings


# ── Prompt 1: Passage NER (HippoRAG, Image 1) ────────────────────────────────
PASSAGE_NER_SYSTEM = (
    "Your task is to extract named entities from the given paragraph.\n"
    "Respond with a JSON list of entities."
)

PASSAGE_NER_USER_TEMPLATE = """\
Paragraph:
{passage}
"""

PASSAGE_NER_FEW_SHOT = [
    {
        "role": "user",
        "content": (
            "Paragraph:\n```\nRadio City\n"
            "Radio City is India's first private FM radio station and was started on 3 July 2001. "
            "It plays Hindi, English and regional songs. Radio City recently forayed into New Media "
            "in May 2008 with the launch of a music portal - PlanetRadiocity.com that offers music "
            "related news, videos, songs, and other music-related features.\n```"
        ),
    },
    {
        "role": "assistant",
        "content": (
            '{"named_entities": ["Radio City", "India", "3 July 2001", '
            '"Hindi", "English", "May 2008", "PlanetRadiocity.com"]}'
        ),
    },
]


# ── Prompt 2: OpenIE (HippoRAG, Image 3) — sentence-level ────────────────────
OPENIE_SYSTEM = """\
Your task is to construct an RDF (Resource Description Framework) graph from the given passages \
and named entity lists.
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph.
Pay attention to the following requirements:
- Each triple should contain at least one, but preferably two, of the named entities in the list \
for each passage.
- Clearly resolve pronouns to their specific names to maintain clarity.

Convert the paragraph into a JSON dict, it has a named entity list and a triple list."""

OPENIE_USER_TEMPLATE = """\
Convert the paragraph into a JSON dict, it has a named entity list and a triple list.
Paragraph:
{sentence}
["named_entities": {named_entities}]"""

OPENIE_FEW_SHOT = [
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
            "named_entities": [
                "Radio City", "India", "3 July 2001",
                "Hindi", "English", "May 2008", "PlanetRadiocity.com"
            ],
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
# ─────────────────────────────────────────────────────────────────────────────


def _get_client() -> OpenAI:
    return OpenAI(base_url=settings.llm_base_url, api_key="ollama")


def _build_supporting_set(sample: dict) -> set[tuple[str, int]]:
    """
    Build a set of (title, sent_idx) pairs that are supporting facts
    for this question.

    Args:
        sample : one HotpotQA question dict

    Returns:
        e.g. {("Radio City", 0), ("Radio City", 2), ("PlanetRadiocity", 1)}
    """
    supporting = set()
    sf = sample.get("supporting_facts", {})
    for title, sent_idx in zip(sf.get("title", []), sf.get("sent_id", [])):
        supporting.add((title, int(sent_idx)))
    return supporting


def _build_passage(title: str, sentences: list[str]) -> str:
    """Join title + all sentences into one paragraph for NER."""
    body = " ".join(s.strip() for s in sentences if s.strip())
    return f"{title}\n{body}"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_ner(passage: str, client: OpenAI) -> list[str]:
    """
    Step 1 — Paragraph-level NER (HippoRAG prompt, Image 1).

    Args:
        passage : full paragraph (title + all sentences joined)
        client  : OpenAI-compatible client

    Returns:
        List of named entity strings.
    """
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": PASSAGE_NER_SYSTEM},
            *PASSAGE_NER_FEW_SHOT,
            {"role": "user", "content": PASSAGE_NER_USER_TEMPLATE.format(passage=passage)},
        ],
        temperature=0,
        max_tokens=4096,
        response_format={"type": "json_object"},
    )
    return _parse_ner(response.choices[0].message.content.strip())


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_openie(sentence: str, named_entities: list[str], client: OpenAI) -> list[list[str]]:
    """
    Step 2 — Sentence-level OpenIE (HippoRAG prompt, Image 3).

    Paragraph-level NER list is passed as context so the LLM can
    resolve pronouns and partial mentions to their full entity names.

    Args:
        sentence       : single sentence to extract triples from
        named_entities : NER list from the parent paragraph
        client         : OpenAI-compatible client

    Returns:
        List of [subject, relation, object] triples.
    """
    ner_json = json.dumps(named_entities, separators=(",", ":"))
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": OPENIE_SYSTEM},
            *OPENIE_FEW_SHOT,
            {
                "role": "user",
                "content": OPENIE_USER_TEMPLATE.format(
                    sentence=sentence,
                    named_entities=ner_json,
                ),
            },
        ],
        temperature=0,
        max_tokens=4096,
        response_format={"type": "json_object"},
    )
    return _parse_openie(response.choices[0].message.content.strip())


# ── Parsers ───────────────────────────────────────────────────────────────────

def _parse_ner(raw: str) -> list[str]:
    if not raw:
        print(f"[ner] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[ner] JSON parse failed: {e}")
        print(f"[ner] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        data = data.get("named_entities", [])
    if not data:
        print(f"[ner] WARNING: empty named_entities in response: {repr(raw[:300])}")
    return [e.strip() for e in data if isinstance(e, str) and e.strip()]


def _parse_openie(raw: str) -> list[list[str]]:
    if not raw:
        print(f"[openie] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[openie] JSON parse failed: {e}")
        print(f"[openie] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        keys = list(data.keys())
        data = data.get("triples", [])
        if not data:
            print(f"[openie] WARNING: no 'triples' key. Keys found: {keys}")
    triples = []
    for item in data:
        if isinstance(item, list) and len(item) == 3:
            s, r, o = [str(x).strip() for x in item]
            if s and r and o:
                triples.append([s, r, o])
        elif isinstance(item, dict):
            s = item.get("subject", item.get("s", "")).strip()
            r = item.get("relation", item.get("r", item.get("p", ""))).strip()
            o = item.get("object",  item.get("o", "")).strip()
            if s and r and o:
                triples.append([s, r, o])
    if not triples:
        print(f"[openie] WARNING: zero triples parsed from: {repr(raw[:300])}")
    return triples


def _strip_fences(raw: str) -> str:
    import re
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()


# ── Main extraction loop ──────────────────────────────────────────────────────

def run_extraction(samples: list[dict], out_path: Path):
    """
    Two-step extraction: NER per paragraph, OpenIE per sentence.

    Output record per sentence:
    {
        "qid":            str,
        "title":          str,
        "sent_idx":       int,
        "is_supporting":  bool,   # True if in supporting_facts
        "named_entities": [str],  # from paragraph-level NER
        "triples":        [[s,r,o], ...]
    }

    graph_builder should only add qid to node.question_ids
    when is_supporting is True.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client  = _get_client()
    written = 0
    skipped = 0

    total_sents = sum(
        len(sents)
        for sample in samples
        for sents in sample["context"]["sentences"]
    )

    with open(out_path, "w", encoding="utf-8") as f:
        with tqdm(total=total_sents, desc="Extracting") as pbar:
            for sample in samples:
                qid        = sample["id"]
                titles     = sample["context"]["title"]
                all_sents  = sample["context"]["sentences"]
                supporting = _build_supporting_set(sample)

                for title, sentences in zip(titles, all_sents):
                    # ── NER: once per paragraph ───────────────────────
                    passage = _build_passage(title, sentences)
                    try:
                        named_entities = extract_ner(passage, client=client)
                    except Exception:
                        named_entities = []
                        skipped += 1

                    # ── OpenIE: once per sentence ─────────────────────
                    for sent_idx, sentence in enumerate(sentences):
                        pbar.update(1)
                        sentence = sentence.strip()
                        if len(sentence) < 10:
                            continue

                        is_supporting = (title, sent_idx) in supporting

                        try:
                            triples = extract_openie(sentence, named_entities, client=client)
                        except Exception:
                            triples = []
                            skipped += 1

                        if not triples:
                            continue

                        record = {
                            "qid":            qid,
                            "title":          title,
                            "sent_idx":       sent_idx,
                            "is_supporting":  is_supporting,
                            "named_entities": named_entities,
                            "triples":        triples,
                        }
                        f.write(json.dumps(record, separators=(",", ":")) + "\n")
                        written += 1

    print(f"\n[extractor] Done. {written} records written, {skipped} skipped.")
    print(f"[extractor] Output → {out_path}")


def main():
    from src.build_graph.hotpotqa_loader import load_questions

    parser = argparse.ArgumentParser()
    parser.add_argument("--split",   choices=["tuning", "full"], default="tuning")
    parser.add_argument("--samples", type=int, default=None)
    args = parser.parse_args()

    questions = load_questions(split=args.split)
    if args.samples is not None:
        questions = questions[:max(1, args.samples)]

    suffix   = f"_{args.samples}" if args.samples else f"_{args.split}"
    out_path = settings.data_dir / "hotpotqa" / "openie" / f"triples{suffix}.jsonl"

    print(f"[extractor] Model     : {settings.llm_model}")
    print(f"[extractor] Endpoint  : {settings.llm_base_url}")
    print(f"[extractor] Questions : {len(questions)}")
    print(f"[extractor] Output    : {out_path}\n")

    run_extraction(questions, out_path)