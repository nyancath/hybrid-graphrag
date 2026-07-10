"""
run_eval.py
===========
CLI entry point for computing Precision@K over an answers JSONL file.

Usage:
    evaluate --answers data/hotpotqa/answers/answers_tuning.jsonl \\
             --graph   data/hotpotqa/graph/graph_tuning.pkl

    evaluate --answers answers_tuning.jsonl \\
             --graph   graph_tuning.pkl \\
             --ks 1 3 5 \\
             --output  results.json
"""

import argparse
import json
from pathlib import Path

from src.build_graph.graph_builder import load_graph
from src.evaluation.precision_at_k import compute_stats
from src.logger import get_logger

logger = get_logger(__name__)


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


def _print_table(stats: dict, ks: list[int]) -> None:
    types = sorted(stats["by_type"].keys())

    header = "| K | Overall | " + " | ".join(t.capitalize() for t in types) + " |"
    sep = "|---|---------|" + "---------|" * len(types)
    print(header)
    print(sep)
    for k in ks:
        overall = stats["overall"][k]
        by_type_cells = " | ".join(
            f"{stats['by_type'][t][k]:.3f}" for t in types
        )
        print(f"| {k} | {overall:.3f}   | {by_type_cells} |")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Precision@K for hybrid-graphrag retrieval."
    )
    parser.add_argument(
        "--answers",
        required=True,
        type=Path,
        help="Path to the answers JSONL produced by generate-answers.",
    )
    parser.add_argument(
        "--graph",
        required=True,
        type=Path,
        help="Path to the graph pickle used during retrieval.",
    )
    parser.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=[1, 3, 5],
        help="K values for Precision@K (default: 1 3 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write full per-question results as JSON.",
    )
    args = parser.parse_args()

    if not args.answers.exists():
        raise FileNotFoundError(f"Answers file not found: {args.answers}")
    if not args.graph.exists():
        raise FileNotFoundError(f"Graph not found: {args.graph}")

    logger.info(f"[eval] Loading graph from {args.graph}")
    G = load_graph(args.graph)

    logger.info(f"[eval] Loading answers from {args.answers}")
    records = _load_jsonl(args.answers)
    logger.info(f"[eval] {len(records)} records loaded")

    missing = sum(1 for r in records if "path_nodes" not in r)
    if missing:
        logger.warning(
            f"[eval] {missing}/{len(records)} records missing 'path_nodes' — "
            "re-run generate-answers to add this field."
        )

    ks = tuple(sorted(set(args.ks)))
    stats = compute_stats(records, G, ks=ks)

    print(f"\nPrecision@K — {len(records)} questions\n")
    _print_table(stats, list(ks))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        logger.info(f"[eval] Full results written to {args.output}")


if __name__ == "__main__":
    main()
