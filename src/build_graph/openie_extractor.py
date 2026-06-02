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
  - triples      : extracted from this sentence only

graph_builder uses is_supporting to decide whether to add qid to node.question_ids.

Usage:
    run-extractor --split tuning
    run-extractor --split full
    run-extractor --samples 10
"""

import json
import re
import argparse
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential

from src.build_graph.hotpotqa_loader import load_questions
from src.settings import settings
from src.clients.extractor import get_extractor_client
from src.logger import get_logger

logger = get_logger(__name__)

# ── Prompt 1: Passage NER (HippoRAG) ─────────────────────────────────────────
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


# ── Prompt 2: OpenIE (HippoRAG) — sentence-level ─────────────────────────────
OPENIE_SYSTEM = """\
Your task is to construct an RDF (Resource Description Framework) graph from the given passages \
and named entity lists.
Respond with a JSON list of triples, with each triple representing a relationship in the RDF graph.
Pay attention to the following requirements:
- Each triple should contain at least one, but preferably two, of the named entities in the list \
for each passage.
- Clearly resolve pronouns to their specific names to maintain clarity.
- If a subject or object is a pronoun (he, she, it, they, him, her, etc.), replace it with the \
most appropriate named entity from the provided named entity list.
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

PRONOUNS = {
    "he", "she", "it", "they", "him", "her", "them", "we", "i",
    "his", "its", "their", "our", "my", "your", "hers", "theirs"
}


def _build_supporting_set(sample: dict) -> set[tuple[str, int]]:
    """
    Builds a set of (title, sent_idx) pairs that are gold supporting facts
    for this question, by zipping the title and sent_id lists together.

    Args:
        sample: one HotpotQA question dict containing a supporting_facts field
                with parallel title and sent_id lists

    Returns:
        Set of (title, sent_idx) tuples e.g. {("Radio City", 0), ("Ed Wood", 2)}
    """
    supporting = set()
    sf = sample.get("supporting_facts", {})
    for title, sent_idx in zip(sf.get("title", []), sf.get("sent_id", [])):
        supporting.add((title, int(sent_idx)))
    return supporting


def _build_passage(title: str, sentences: list[str]) -> str:
    """
    Joins the title and all sentences into a single paragraph string
    for use as input to the paragraph-level NER prompt.    

    Args:
        title    : Wikipedia article title for this paragraph
        sentences: list of sentence strings belonging to this paragraph

    Returns:
        Single string with title on the first line followed by all sentences joined.
    """
    body = " ".join(s.strip() for s in sentences if s.strip())
    return f"{title}\n{body}"


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
def extract_ner(passage: str, client: OpenAI) -> list[str]:
    """
    Runs paragraph-level Named Entity Recognition using HippoRAG's NER prompt.
    Sends a one-shot prompt to the LLM and parses the JSON response.
    Retries up to 3 times with exponential backoff on failure.    

    Args:
        passage: full paragraph string (title + all sentences joined) to extract entities from
        client : OpenAI-compatible client pointed at the LLM endpoint

    Returns:
        List of named entity strings extracted from the paragraph.
        Returns empty list if the LLM call fails after retries.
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
    Runs sentence-level OpenIE using HippoRAG's OpenIE prompt.
    The named_entities list is passed alongside the sentence so the LLM can resolve
    pronouns (e.g. "He" → "Scott Derrickson") using the full paragraph context.
    Retries up to 3 times with exponential backoff on failure.    

    Args:
        sentence       : single sentence string to extract triples from
        named_entities : paragraph-level NER list passed as context
        client         : OpenAI-compatible client pointed at the LLM endpoint

    Returns:
        List of [subject, relation, object] triples extracted from the sentence.
        Returns empty list if the LLM call fails after retries.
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


def _normalize(text: str) -> str:
    """
    Replaces unicode quotes and dashes with spaces, lowercases the string,
    and strips all remaining punctuation. Used for substring matching in
    the hallucination filter.    

    Args:
        text: raw string to normalize

    Returns:
        Normalized lowercase string with punctuation removed.
    """
    text = text.replace('\u201c', ' ').replace('\u201d', ' ')
    text = text.replace('\u2018', ' ').replace('\u2019', ' ')
    text = text.replace('\u2013', ' ').replace('\u2014', ' ')
    return re.sub(r'[^\w\s]', ' ', text.lower()).strip()


def _filter_hallucinated_triples(
    triples: list[list[str]],
    sentence: str,
) -> list[list[str]]:
    """
    Removes triples where the object does not appear literally in the sentence,
    which indicates the LLM hallucinated facts from the NER context list rather
    than extracting them from the sentence itself.

    Subject validation is relaxed: if the sentence contains a pronoun, the subject
    is allowed to be a resolved entity name (e.g. "He" → "Scott Derrickson") even
    if it doesn't appear literally in the sentence. This is expected and correct
    behaviour from the pronoun resolution instruction in the OpenIE prompt.

    Object validation is strict: the object must always appear literally in the
    sentence since resolved pronoun objects are not expected.    

    Args:
        triples : list of [subject, relation, object] triples from extract_openie
        sentence: the original sentence the triples were extracted from

    Returns:
        Filtered list of [subject, relation, object] triples grounded in the sentence.
    """
    sentence_norm = _normalize(sentence)
    filtered = []
    for s, r, o in triples:
        s_norm = _normalize(s)
        o_norm = _normalize(o)

        s_in_sentence = s_norm in sentence_norm
        o_in_sentence = o_norm in sentence_norm

        s_is_pronoun_in_sentence = any(
            _normalize(w) in PRONOUNS
            for w in sentence.split()
        )

        s_valid = s_in_sentence or s_is_pronoun_in_sentence
        o_valid = o_in_sentence

        if s_valid and o_valid:
            filtered.append([s, r, o])
    return filtered


# ── Parsers ───────────────────────────────────────────────────────────────────

def _parse_ner(raw: str) -> list[str]:
    """
    Parses the LLM's NER response into a flat list of entity strings.
    Handles markdown code fences, empty responses, and malformed JSON gracefully.    

    Args:
        raw: raw string response from the LLM

    Returns:
        List of entity strings. Returns empty list on any parse failure.
    """
    if not raw:
        logger.warning("[ner] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"[ner] JSON parse failed: {e}")
        logger.warning(f"[ner] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        data = data.get("named_entities", [])
    if not data:
        logger.warning(f"[ner] WARNING: empty named_entities in response: {repr(raw[:300])}")
    return [e.strip() for e in data if isinstance(e, str) and e.strip()]


def _parse_openie(raw: str) -> list[list[str]]:
    """
    Parses the LLM's OpenIE response into a list of [subject, relation, object] triples.
    Handles both list-of-lists and list-of-dicts formats from the LLM.
    Triples that are not exactly 3 elements are silently dropped.
    Handles markdown code fences, empty responses, and malformed JSON gracefully.

    Args:
        raw: raw string response from the LLM

    Returns:
        List of [subject, relation, object] triples. Returns empty list on any parse failure.
    """
    if not raw:
        logger.warning("[openie] WARNING: empty raw response")
        return []
    raw = _strip_fences(raw)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning(f"[openie] JSON parse failed: {e}")
        logger.warning(f"[openie] Raw was: {repr(raw[:300])}")
        return []
    if isinstance(data, dict):
        keys = list(data.keys())
        data = data.get("triples", [])
        if not data:
            logger.warning(f"[openie] WARNING: no 'triples' key. Keys found: {keys}")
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
        logger.warning(f"[openie] WARNING: zero triples parsed from: {repr(raw[:300])}")
    return triples


def _strip_fences(raw: str) -> str:
    """
    Removes markdown code fences from LLM output so the content can be parsed as JSON. 
      
    Args:
        raw: raw string that may contain markdown code fences (```json ... ```)

    Returns:
        String with code fences removed and whitespace stripped.
    """
    raw = re.sub(r"```(?:json)?\s*", "", raw)
    return raw.strip()


# ── Main extraction loop ──────────────────────────────────────────────────────

def run_extraction(samples: list[dict], out_path: Path):
    """
    Runs the full two-step extraction pipeline over all questions.
    For each question, iterates over all context paragraphs. For each paragraph,
    runs NER once on the full paragraph, then runs OpenIE on each sentence
    individually using the paragraph NER list as context.

    Each sentence that produces at least one valid triple after hallucination
    filtering is written as one JSONL record. Sentences producing no valid
    triples are skipped.

    Output record format per sentence:
        {
            "qid":           str,   — HotpotQA question ID
            "title":         str,   — Wikipedia article title
            "sent_idx":      int,   — sentence index within the paragraph
            "is_supporting": bool,  — True if this sentence is a gold supporting fact
            "triples":       list   — list of [subject, relation, object] triples
        }    

    Args:
        samples : list of HotpotQA question dicts from load_questions()
        out_path: path to write the output JSONL file

    Returns:
        None. Writes results to out_path as JSONL.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    client  = get_extractor_client()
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
                            triples = _filter_hallucinated_triples(triples, sentence)
                        except Exception:
                            triples = []
                            skipped += 1

                        if not triples:
                            skipped += 1
                            continue

                        record = {
                            "qid":           qid,
                            "title":         title,
                            "sent_idx":      sent_idx,
                            "is_supporting": is_supporting,
                            "triples":       triples,
                        }
                        f.write(json.dumps(record, separators=(",", ":")) + "\n")
                        written += 1

    logger.info(f"\n[extractor] Done. {written} records written, {skipped} skipped.")
    logger.info(f"[extractor] Output → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",   choices=["tuning", "full"], default="tuning")
    parser.add_argument("--samples", type=int, default=None)
    args = parser.parse_args()

    questions = load_questions(split=args.split)
    if args.samples is not None:
        questions = questions[:max(1, args.samples)]

    suffix   = f"_{args.samples}" if args.samples else f"_{args.split}"
    out_path = settings.data_dir / "hotpotqa" / "openie" / f"triples{suffix}.jsonl"

    logger.info(f"[extractor] Model     : {settings.llm_model}")
    logger.info(f"[extractor] Endpoint  : {settings.llm_base_url}")
    logger.info(f"[extractor] Questions : {len(questions)}")
    logger.info(f"[extractor] Output    : {out_path}\n")

    run_extraction(questions, out_path)