"""
run_judge.py
============
CLI entry point for the pairwise LLM-judge win-rate evaluation.

Compares Hybrid GraphRAG's answers against PathRAG's answers on the same
questions, judged by GPT-4o-mini across the five PathRAG dimensions
(Comprehensiveness, Diversity, Logicality, Coherence, Relevance), and reports the
win rate — the fraction of questions each method is preferred — overall and by
question type.

Answers are joined on question id (our ``qid`` == PathRAG ``id``); only the
intersection is judged. Each pair is judged in both answer orderings by default
to cancel position bias (disable with ``--no-swap``).

Usage:
    judge-answers --ours    data/hotpotqa/answers/answers_tuning.jsonl \\
                  --pathrag data/hotpotqa/answers/pathrag_answers_v2_para.json

    judge-answers --ours answers_2.jsonl --pathrag pathrag_answers_v2_para.json \\
                  --samples 2 --output results_winrate.json

    judge-answers --ours answers_2.jsonl --pathrag pathrag_answers_v2_para.json --no-swap
"""

import argparse
import json
from pathlib import Path

from src.settings import settings
from src.logger import get_logger
from src.clients.llm import get_openai_client
from src.generation.answer_generator import FALLBACK_ANSWER
from .judge import DIMENSIONS, OURS, PATHRAG, TIE, compute_winrate_stats

logger = get_logger(__name__)


# ── Loading & joining ────────────────────────────────────────────────────────

def _load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _load_pathrag(path: Path) -> dict[str, dict]:
    """Load PathRAG's ``{summary, details}`` JSON into an ``{id: detail}`` map."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    details = data.get("details", data if isinstance(data, list) else [])
    return {d["id"]: d for d in details if "id" in d}


def _usable(answer: str | None) -> bool:
    """An answer is judgeable if it is non-empty and not the generator fallback."""
    a = (answer or "").strip()
    return bool(a) and a != FALLBACK_ANSWER


def _join(ours_records: list[dict], pathrag_by_id: dict[str, dict]) -> list[dict]:
    """Inner-join ours × PathRAG on qid==id, keeping only judgeable pairs.

    Returns pairs of ``{qid, type, question, ours, pathrag}`` in the order they
    appear in ``ours_records``.
    """
    pairs: list[dict] = []
    for rec in ours_records:
        qid = rec.get("qid")
        pr = pathrag_by_id.get(qid)
        if pr is None:
            continue
        ours_ans = rec.get("generated_answer")
        pathrag_ans = pr.get("generated_answer")
        if not (_usable(ours_ans) and _usable(pathrag_ans)):
            continue
        pairs.append({
            "qid": qid,
            "type": rec.get("type"),
            "question": rec.get("question", ""),
            "ours": ours_ans.strip(),
            "pathrag": pathrag_ans.strip(),
        })
    return pairs


# ── Reporting ────────────────────────────────────────────────────────────────

def _print_table(stats: dict) -> None:
    overall = stats["overall"]
    print("| Dimension          | Hybrid GraphRAG | PathRAG  | Tie      |")
    print("|--------------------|-----------------|----------|----------|")

    sums = {OURS: 0.0, PATHRAG: 0.0, TIE: 0.0}
    for dim in DIMENSIONS:
        r = overall[dim]
        print(
            f"| {dim.capitalize():<18} "
            f"| {r['ours_win_rate']:>14.1%} "
            f"| {r['pathrag_win_rate']:>7.1%} "
            f"| {r['tie_rate']:>7.1%} |"
        )
        sums[OURS] += r["ours_win_rate"]
        sums[PATHRAG] += r["pathrag_win_rate"]
        sums[TIE] += r["tie_rate"]

    d = len(DIMENSIONS)
    print(
        f"| {'Average':<18} "
        f"| {sums[OURS] / d:>14.1%} "
        f"| {sums[PATHRAG] / d:>7.1%} "
        f"| {sums[TIE] / d:>7.1%} |"
    )
    swap_state = "on" if stats["swap"] else "off"
    print(f"\nn = {stats['n']} pairs judged ({stats['n_skipped']} skipped), swap={swap_state}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pairwise LLM-judge win-rate evaluation (Hybrid GraphRAG vs PathRAG)."
    )
    parser.add_argument(
        "--ours",
        required=True,
        type=Path,
        help="Path to our answers JSONL produced by generate-answers.",
    )
    parser.add_argument(
        "--pathrag",
        required=True,
        type=Path,
        help="Path to the PathRAG answers JSON ({summary, details}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=settings.judge_model,
        help=f"Judge model name (default: {settings.judge_model}).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Judge only the first N joined pairs (cost control / smoke test).",
    )
    parser.add_argument(
        "--no-swap",
        action="store_true",
        help="Disable position-swap (judge each pair in a single ordering).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full per-question results as JSON.",
    )
    args = parser.parse_args()

    if not args.ours.exists():
        raise FileNotFoundError(f"Our answers file not found: {args.ours}")
    if not args.pathrag.exists():
        raise FileNotFoundError(f"PathRAG answers file not found: {args.pathrag}")

    logger.info(f"[judge] Loading our answers   : {args.ours}")
    ours_records = _load_jsonl(args.ours)
    logger.info(f"[judge] Loading PathRAG answers: {args.pathrag}")
    pathrag_by_id = _load_pathrag(args.pathrag)

    pairs = _join(ours_records, pathrag_by_id)
    logger.info(
        f"[judge] {len(ours_records)} ours × {len(pathrag_by_id)} pathrag "
        f"→ {len(pairs)} judgeable pairs"
    )
    if args.samples is not None:
        pairs = pairs[: max(1, args.samples)]

    swap = not args.no_swap
    logger.info(f"[judge] Judge model: {args.model} | swap: {'on' if swap else 'off'}")

    client = get_openai_client()
    stats = compute_winrate_stats(pairs, client, args.model, swap=swap)

    print(
        f"\nPairwise win rate — Hybrid GraphRAG vs PathRAG "
        f"(LLM judge: {args.model}) — {stats['n']} questions\n"
    )
    _print_table(stats)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        logger.info(f"[judge] Full results written to {args.output}")


if __name__ == "__main__":
    main()
