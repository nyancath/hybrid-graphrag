"""
hotpotqa_loader.py
==================
Downloads HotpotQA distractor dev set, builds supporting facts lookup,
and saves processed files for use in extraction and graph construction.

Directory structure produced:
    <data_dir>/hotpotqa/
        raw/
            hotpot_dev_distractor.json         # raw download, never modified
        processed/
            questions_200.json                 # first 200 questions for hyperparameter tuning
            questions_full.json                # all 7405 questions for final evaluation
            supporting_facts_lookup.json       # {question_id: [[title, sent_idx], ...]}

Usage:
    load-hotpotqa
    load-hotpotqa --preview
    load-hotpotqa --force
"""

import json
import argparse
from pathlib import Path
from datasets import load_dataset

from src.settings import settings
from src.logger import get_logger

logger = get_logger(__name__)


# ── Config ────────────────────────────────────────────────────────────────────
TUNING_SAMPLE = 200
# ─────────────────────────────────────────────────────────────────────────────


def download_hotpotqa(raw_dir: Path, force: bool = False) -> list[dict]:
    """
    Downloads HotpotQA distractor validation set from HuggingFace and
    saves it to raw_dir. Skips download if file already exists unless
    force=True.    

    Args:
        raw_dir : directory to save raw data
        force   : if True, re-download even if file exists

    Returns:
        List of raw HotpotQA sample dicts.
    """
    raw_path = raw_dir / "hotpot_dev_distractor.json"

    if raw_path.exists() and not force:
        logger.info(f"[loader] Raw data already exists at {raw_path}, skipping download.")
        with open(raw_path, "r", encoding="utf-8") as f:
            return json.load(f)

    logger.info("[loader] Downloading HotpotQA distractor validation set...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    samples = [dict(row) for row in ds]

    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)

    logger.info(f"[loader] Saved {len(samples)} samples to {raw_path}")
    return samples


def build_supporting_facts_lookup(samples: list[dict]) -> dict[str, list]:
    """
    Builds a lookup from question_id to its supporting fact
    (paragraph_title, sentence_index) pairs.

    Args:
        samples : list of raw HotpotQA sample dicts

    Returns:
        Dict mapping question_id -> list of [title, sent_idx] pairs.

    Example:
        {"5a8b57f2...": [["Albert Einstein", 0], ["Albert Einstein", 1]]}
    """
    lookup = {}
    for sample in samples:
        q_id     = sample["id"]
        titles   = sample["supporting_facts"]["title"]
        sent_ids = sample["supporting_facts"]["sent_id"]
        lookup[q_id] = [
            [title, sent_idx]
            for title, sent_idx in zip(titles, sent_ids)
        ]
    return lookup


def save_processed(
    samples: list[dict],
    processed_dir: Path,
    lookup: dict,
    force: bool = False
):
    """
    Saves tuning sample, full sample, and supporting facts lookup to disk.
    Skips files that already exist unless force=True.    

    Args:
        samples       : full list of HotpotQA sample dicts
        processed_dir : directory to save processed files
        lookup        : supporting facts lookup dict
        force         : if True, overwrite existing files

    Returns:
        None
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "questions_200.json":           samples[:TUNING_SAMPLE],
        "questions_full.json":          samples,
        "supporting_facts_lookup.json": lookup,
    }

    for filename, data in files.items():
        path = processed_dir / filename
        if path.exists() and not force:
            logger.info(f"[loader] {filename} already exists, skipping. Use --force to overwrite.")
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"[loader] Saved {len(data)} entries -> {path}")


def load_questions(split: str = "tuning") -> list[dict]:
    """
    Loads processed questions from disk.   

    Args:
        split : "tuning" for 200 questions, "full" for all 7405

    Returns:
        List of HotpotQA sample dicts.
    """
    filename = "questions_200.json" if split == "tuning" else "questions_full.json"
    path = settings.data_dir / "hotpotqa" / "processed" / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            f"Run load-hotpotqa first."
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_supporting_facts_lookup() -> dict:
    """
    Loads supporting facts lookup from disk.

    Returns:
        Dict mapping question_id -> list of [title, sent_idx] pairs.
    """
    path = settings.data_dir / "hotpotqa" / "processed" / "supporting_facts_lookup.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Supporting facts lookup not found at {path}. "
            f"Run load-hotpotqa first."
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


__all__ = [
    "load_questions",
    "load_supporting_facts_lookup",
]


# ── Diagnostics (script-only) ─────────────────────────────────────────────────
def _validate_sample(sample: dict):
    required = ["id", "question", "supporting_facts", "context"]
    for field in required:
        assert field in sample, f"Missing field: {field}"
    assert "title"     in sample["supporting_facts"]
    assert "sent_id"   in sample["supporting_facts"]
    assert "title"     in sample["context"]
    assert "sentences" in sample["context"]
    n_titles = len(sample["context"]["title"])
    n_sents  = len(sample["context"]["sentences"])
    assert n_titles == n_sents, f"title/sentences mismatch: {n_titles} vs {n_sents}"


def _print_preview(samples: list[dict], lookup: dict, n: int = 3):
    for sample in samples[:n]:
        logger.info(f"\n{'─'*60}")
        logger.info(f"  ID       : {sample['id']}")
        logger.info(f"  Question : {sample['question']}")
        logger.info(f"  Answer   : {sample.get('answer', 'N/A')}")
        logger.info(f"  Supporting facts:")
        ctx = dict(zip(sample["context"]["title"], sample["context"]["sentences"]))
        for title, sent_id in lookup.get(sample["id"], []):
            text = ctx.get(title, [])[sent_id] if title in ctx else ""
            logger.info(f"    [{title}, sent {sent_id}]: {text}")
        logger.info(f"  Context paragraphs: {len(sample['context']['title'])}")


def _print_stats(samples: list[dict], lookup: dict):
    facts_per_q = [len(v) for v in lookup.values()]
    logger.info(f"\n[loader] Dataset stats:")
    logger.info(f"  Total questions            : {len(samples)}")
    logger.info(f"  Tuning sample              : {TUNING_SAMPLE}")
    logger.info(f"  Avg supporting facts/q     : {sum(facts_per_q)/len(facts_per_q):.1f}")
    logger.info(f"  Min / Max supporting facts : {min(facts_per_q)} / {max(facts_per_q)}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print first 3 samples after loading"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing files"
    )
    args = parser.parse_args()

    raw_dir       = settings.data_dir / "hotpotqa" / "raw"
    processed_dir = settings.data_dir / "hotpotqa" / "processed"

    samples = download_hotpotqa(raw_dir, force=args.force)
    _validate_sample(samples[0])
    logger.info("[loader] Sample structure validated ✓")

    lookup = build_supporting_facts_lookup(samples)
    save_processed(samples, processed_dir, lookup, force=args.force)
    _print_stats(samples, lookup)

    if args.preview:
        _print_preview(samples, lookup)

    logger.info("\n[loader] Done. Ready for extraction and graph construction.")
