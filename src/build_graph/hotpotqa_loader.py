"""
hotpotqa_loader.py
==================
Downloads HotpotQA distractor dev set, builds supporting facts lookup,
and saves processed files for use in graph construction.

Directory structure produced:
    <DATA_DIR>/hotpotqa/
        raw/
            hotpot_dev_distractor.json         # raw download, never modified
        processed/
            questions_200.json                 # first 200 questions for hyperparameter tuning
            questions_full.json                # all 7410 questions for final evaluation
            supporting_facts_lookup.json       # {question_id: [[title, sent_idx], ...]}

Environment variables (.env):
    DATA_DIR=C:/THESIS/src/data

Usage:
    python hotpotqa_loader.py
    python hotpotqa_loader.py --preview
"""

import os
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv
from datasets import load_dataset

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
DEFAULT_DATA_DIR = Path(os.getenv("DATA_DIR", "src/data"))
TUNING_SAMPLE    = 200
# ─────────────────────────────────────────────────────────────────────────────


def download_hotpotqa(raw_dir: Path) -> list[dict]:
    """
    Download HotpotQA distractor validation set from HuggingFace.
    Saves raw data to disk and returns full list of samples.
    Skips download if raw file already exists.
    """
    raw_path = raw_dir / "hotpot_dev_distractor.json"

    if raw_path.exists():
        print(f"[loader] Raw data already exists at {raw_path}, skipping download.")
        with open(raw_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("[loader] Downloading HotpotQA distractor validation set...")
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    samples = [dict(row) for row in ds]

    raw_dir.mkdir(parents=True, exist_ok=True)
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)

    print(f"[loader] Saved {len(samples)} samples to {raw_path}")
    return samples


def build_supporting_facts_lookup(samples: list[dict]) -> dict[str, list]:
    """
    Build lookup: question_id -> list of [paragraph_title, sentence_index] pairs.

    Example:
    {
        "5a8b57f2...": [["Albert Einstein", 0], ["Albert Einstein", 1]],
        "5ac1b8ee...": [["United States", 0]]
    }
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


def save_processed(samples: list[dict], processed_dir: Path, lookup: dict):
    """
    Save tuning sample, full sample, and supporting facts lookup to disk.
    Skips files that already exist.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "questions_200.json":           samples[:TUNING_SAMPLE],
        "questions_full.json":          samples,
        "supporting_facts_lookup.json": lookup,
    }

    for filename, data in files.items():
        path = processed_dir / filename
        if path.exists():
            print(f"[loader] {filename} already exists, skipping.")
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"[loader] Saved {len(data)} entries -> {path}")


def load_questions(data_dir: Path = DEFAULT_DATA_DIR, split: str = "tuning") -> list[dict]:
    """
    Load questions from disk.

    Args:
        data_dir : root data directory, defaults to DATA_DIR from .env
        split    : "tuning" for 200 questions, "full" for all 7410

    Returns:
        List of HotpotQA sample dicts.
    """
    filename = "questions_200.json" if split == "tuning" else "questions_full.json"
    path = data_dir / "hotpotqa" / "processed" / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Processed data not found at {path}. "
            f"Run hotpotqa_loader.py first."
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_supporting_facts_lookup(data_dir: Path = DEFAULT_DATA_DIR) -> dict:
    """
    Load supporting facts lookup from disk.

    Args:
        data_dir : root data directory, defaults to DATA_DIR from .env

    Returns:
        Dict mapping question_id -> list of [title, sent_idx] pairs.
    """
    path = data_dir / "hotpotqa" / "processed" / "supporting_facts_lookup.json"

    if not path.exists():
        raise FileNotFoundError(
            f"Supporting facts lookup not found at {path}. "
            f"Run hotpotqa_loader.py first."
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
        print(f"\n{'─'*60}")
        print(f"  ID       : {sample['id']}")
        print(f"  Question : {sample['question']}")
        print(f"  Answer   : {sample.get('answer', 'N/A')}")
        print(f"  Supporting facts:")
        ctx = dict(zip(sample["context"]["title"], sample["context"]["sentences"]))
        for title, sent_id in lookup.get(sample["id"], []):
            text = ctx.get(title, [])[sent_id] if title in ctx else ""
            print(f"    [{title}, sent {sent_id}]: {text}")
        print(f"  Context paragraphs: {len(sample['context']['title'])}")


def _print_stats(samples: list[dict], lookup: dict):
    facts_per_q = [len(v) for v in lookup.values()]
    print(f"\n[loader] Dataset stats:")
    print(f"  Total questions            : {len(samples)}")
    print(f"  Tuning sample              : {TUNING_SAMPLE}")
    print(f"  Avg supporting facts/q     : {sum(facts_per_q)/len(facts_per_q):.1f}")
    print(f"  Min / Max supporting facts : {min(facts_per_q)} / {max(facts_per_q)}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Override DATA_DIR from .env")
    parser.add_argument("--preview", action="store_true",
                        help="Print first 3 samples after loading")
    args = parser.parse_args()

    raw_dir       = args.data_dir / "hotpotqa" / "raw"
    processed_dir = args.data_dir / "hotpotqa" / "processed"

    samples = download_hotpotqa(raw_dir)
    _validate_sample(samples[0])
    print("[loader] Sample structure validated ✓")

    lookup = build_supporting_facts_lookup(samples)
    save_processed(samples, processed_dir, lookup)
    _print_stats(samples, lookup)

    if args.preview:
        _print_preview(samples, lookup)

    print("\n[loader] Done. Ready for graph construction.")