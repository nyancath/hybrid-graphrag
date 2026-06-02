"""
openie_extractor.py
===================
Orchestrates two-step extraction pipeline (NER + OpenIE) for knowledge graph construction.
Uses HippoRAG-style prompts to extract named entities and relationships from text.

Output:
  Writes JSONL to: {data_dir}/hotpotqa/triples/
  Record format:
    {
        "qid":           str,   — HotpotQA question ID
        "title":         str,   — Wikipedia article title
        "sent_idx":      int,   — sentence index within that paragraph
        "is_supporting": bool,  — True if this sentence is a gold supporting fact
        "triples":       list   — list of [subject, relation, object] triples
    }

Usage:
    run-extractor --split tuning
    run-extractor --split full
    run-extractor --samples 10
"""

import json
import argparse
from pathlib import Path
from tqdm import tqdm

from src.loaders.hotpotqa_loader import load_questions
from src.extraction.ner_extractor import extract_ner
from src.extraction.openie_extraction import extract_openie, filter_hallucinated_triples
from src.settings import settings
from src.clients.extractor import get_extractor_client
from src.logger import get_logger

logger = get_logger(__name__)


# ── Utility functions ─────────────────────────────────────────────────────────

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

    Output:
        Writes to {out_path} in JSONL format. Each line is a JSON record.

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
                            triples = filter_hallucinated_triples(triples, sentence)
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
    out_path = settings.data_dir / "hotpotqa" / "triples" / f"triples{suffix}.jsonl"

    logger.info(f"[extractor] Model     : {settings.llm_model}")
    logger.info(f"[extractor] Endpoint  : {settings.llm_base_url}")
    logger.info(f"[extractor] Questions : {len(questions)}")
    logger.info(f"[extractor] Output    : {out_path}\n")

    run_extraction(questions, out_path)
