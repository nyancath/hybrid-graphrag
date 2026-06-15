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

Checkpoint / resume:
  Resume is automatic. If the output JSONL already exists, the extractor reads
  the set of (qid, title, sent_idx) records already on disk and skips them on
  the next run. Successful-but-empty extractions are checkpointed as
  ``{"triples": []}`` markers so they are not re-run. LLM-side errors (NER /
  OpenIE exceptions) are *not* checkpointed so the next run retries them.

  The file is line-buffered, so Ctrl+C never tears a partially-written record.

Usage:
    run-extractor --split tuning
    run-extractor --split full
    run-extractor --samples 10
    run-extractor --samples 1000               # resumes if file exists
    run-extractor --samples 1000 --restart     # wipe checkpoint, start fresh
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


def _load_done_keys(out_path: Path) -> set[tuple[str, str, int]]:
    """
    Reads an existing checkpoint JSONL and returns the set of
    ``(qid, title, sent_idx)`` records already on disk.

    Malformed or partial lines (e.g. from a Ctrl+C mid-write) are silently
    skipped — the next run will re-attempt those sentences.

    Args:
        out_path: path to the JSONL that may already contain completed records

    Returns:
        Set of (qid, title, sent_idx) keys to skip on the next run. Empty set
        if the file does not exist.
    """
    if not out_path.exists():
        return set()
    done: set[tuple[str, str, int]] = set()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((rec["qid"], rec["title"], int(rec["sent_idx"])))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return done


# ── Main extraction loop ──────────────────────────────────────────────────────

def run_extraction(samples: list[dict], out_path: Path, *, restart: bool = False):
    """
    Runs the full two-step extraction pipeline over all questions with
    sentence-level checkpointing.

    For each question, iterates over all context paragraphs. For each paragraph,
    runs NER once on the full paragraph, then runs OpenIE on each sentence
    individually using the paragraph NER list as context.

    Every sentence that the LLM successfully answers — whether or not the
    answer survives the hallucination filter — is written as one JSONL record
    and added to the in-memory checkpoint set. LLM-side exceptions are *not*
    checkpointed, so the next run retries them.

    Output:
        Writes to {out_path} in JSONL format. Each line is a JSON record.
        File is opened with line buffering so completed records survive
        Ctrl+C.

    Args:
        samples : list of HotpotQA question dicts from load_questions()
        out_path: path to write the output JSONL file
        restart : if True, delete any existing output file and start fresh.
                  Defaults to False (resume).

    Returns:
        None. Writes results to out_path as JSONL.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if restart and out_path.exists():
        out_path.unlink()

    done = _load_done_keys(out_path)
    if done:
        logger.info(f"[extractor] Resuming: {len(done):,} sentence-records already on disk.")

    mode   = "a" if out_path.exists() else "w"
    client = get_extractor_client()

    written_now = 0   # new records this session, with at least one surviving triple
    empty_now   = 0   # new records this session, with [] after hallucination filter (checkpointed)
    error_now   = 0   # sentences whose LLM call raised (not checkpointed — will retry)

    total_sents = sum(
        len(sents)
        for sample in samples
        for sents in sample["context"]["sentences"]
    )

    # buffering=1 → line-buffered text mode. Each completed json.dumps + "\n"
    # is flushed to disk immediately, so Ctrl+C never tears a record.
    with open(out_path, mode, encoding="utf-8", buffering=1) as f:
        with tqdm(total=total_sents, desc="Extracting") as pbar:
            for sample in samples:
                qid        = sample["id"]
                titles     = sample["context"]["title"]
                all_sents  = sample["context"]["sentences"]
                supporting = _build_supporting_set(sample)

                for title, sentences in zip(titles, all_sents):
                    # Whole-paragraph fast-path: every sentence already on disk → skip NER too.
                    if sentences and all((qid, title, i) in done for i in range(len(sentences))):
                        pbar.update(len(sentences))
                        continue

                    # ── NER: once per paragraph ───────────────────────
                    passage = _build_passage(title, sentences)
                    try:
                        named_entities = extract_ner(passage, client=client)
                    except Exception as e:
                        # Don't checkpoint anything from this paragraph — future runs retry.
                        logger.warning(f"[ner] {qid}/{title!r}: {type(e).__name__}: {e}")
                        pbar.update(len(sentences))
                        error_now += len(sentences)
                        continue

                    # ── OpenIE: once per sentence ─────────────────────
                    for sent_idx, sentence in enumerate(sentences):
                        pbar.update(1)

                        if (qid, title, sent_idx) in done:
                            continue

                        sentence = sentence.strip()
                        if len(sentence) < 10:
                            continue

                        is_supporting = (title, sent_idx) in supporting

                        try:
                            raw_triples = extract_openie(sentence, named_entities, client=client)
                            triples     = filter_hallucinated_triples(raw_triples, sentence)
                        except Exception as e:
                            # Don't checkpoint — future runs retry.
                            logger.warning(f"[openie] {qid}/{title!r}/{sent_idx}: {type(e).__name__}: {e}")
                            error_now += 1
                            continue

                        record = {
                            "qid":           qid,
                            "title":         title,
                            "sent_idx":      sent_idx,
                            "is_supporting": is_supporting,
                            "triples":       triples,
                        }
                        f.write(json.dumps(record, separators=(",", ":")) + "\n")
                        done.add((qid, title, sent_idx))

                        if triples:
                            written_now += 1
                        else:
                            empty_now += 1
                            if not raw_triples:
                                cause = "LLM returned no triples"
                            else:
                                cause = f"all {len(raw_triples)} triples stripped by hallucination filter"
                            logger.warning(
                                f"[openie] {qid}/{title!r}/{sent_idx}: empty result "
                                f"({cause}): {sentence[:150]!r}"
                            )

    logger.info(
        f"\n[extractor] Session: {written_now} new with triples, "
        f"{empty_now} new empty (checkpointed), "
        f"{error_now} errored (will retry)."
    )
    logger.info(f"[extractor] Total on disk: {len(done):,} sentence-records.")
    logger.info(f"[extractor] Output → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split",   choices=["tuning", "full"], default="tuning")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--out-path", type=str, default=None, help="Explicit output path for triples JSONL file")
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Discard any existing output file and re-extract from scratch.",
    )
    args = parser.parse_args()

    questions = load_questions(split=args.split)
    if args.samples is not None:
        questions = questions[:max(1, args.samples)]

    if args.out_path:
        out_path = Path(args.out_path)
    else:
        suffix   = f"_{args.samples}" if args.samples else f"_{args.split}"
        out_path = settings.data_dir / "hotpotqa" / "triples" / f"triples{suffix}.jsonl"

    logger.info(f"[extractor] Model     : {settings.llm_model}")
    logger.info(f"[extractor] Endpoint  : {settings.llm_base_url}")
    logger.info(f"[extractor] Questions : {len(questions)}")
    logger.info(f"[extractor] Output    : {out_path}")
    if args.restart:
        logger.info("[extractor] Mode      : --restart (wipes existing output)\n")
    elif out_path.exists():
        logger.info("[extractor] Mode      : resume (file exists; pass --restart to wipe)\n")
    else:
        logger.info("[extractor] Mode      : fresh run\n")

    run_extraction(questions, out_path, restart=args.restart)


if __name__ == "__main__":
    main()