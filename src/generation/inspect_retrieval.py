"""
inspect_retrieval.py
=====================
Run the retrieval pipeline for a question and dump Phase 1 + Phase 2 output —
everything the system produces *right before* the answer LLM call.

    question ──▶ SeedRetriever ──▶ Phase1 (EA-PPR) ──▶ Phase2 (VGBS) ──▶ [STOP]

No answer is generated; the final ``generate_answer`` step is deliberately
skipped. The last thing printed is the serialized reasoning-path block that
would otherwise be interpolated into the answer prompt.

Usage:
    inspect-retrieval --query "Were Scott Derrickson and Ed Wood the same nationality?" \\
        --graph-path "data/graph_1000(1).pkl"

    # or pull a question from the dataset by index (mirrors generate-answers):
    inspect-retrieval --split full --index 0 --graph-path "data/graph_1000(1).pkl"

    inspect-retrieval ... --json          # machine-readable dump instead of pretty text
"""

import json
import argparse
from pathlib import Path

from src.settings import settings
from src.logger import get_logger
from src.loaders.hotpotqa_loader import load_questions
from src.build_graph.graph_builder import load_graph
from src.graph import NetworkXGraphAdapter
from src.clients.embedder import get_embedder
from src.seeds import SeedConfig, SeedRetriever
from src.retriever import HybridRetriever
from src.generation.answer_generator import _serialize_paths
from src.prompts import answer_prompts

logger = get_logger(__name__)


def _resolve_query(args) -> tuple[str, str | None]:
    """Return (question, gold_answer|None) from --query or the dataset."""
    if args.query:
        return args.query, None
    questions = load_questions(split=args.split)
    if not 0 <= args.index < len(questions):
        raise IndexError(f"--index {args.index} out of range (0..{len(questions) - 1})")
    q = questions[args.index]
    return q["question"], q.get("answer")


def _pretty(query: str, gold: str | None, result, paths_block: str) -> None:
    p1, p2 = result.phase1, result.phase2

    print(f"\n{'=' * 78}\nQUESTION: {query}")
    if gold is not None:
        print(f"GOLD    : {gold}")

    print(f"\n── Phase 1 (Entropy-Aware PPR) {'─' * 47}")
    print(f"  seeds S            : {p1.seeds}")
    print(f"  entropy core C_k-1 : {len(p1.candidate_nodes)} nodes  {p1.candidate_nodes[:12]}"
          + (" ..." if len(p1.candidate_nodes) > 12 else ""))
    print(f"  recovered bridges  : {len(p1.recovered_nodes)} nodes  {p1.recovered_nodes[:12]}"
          + (" ..." if len(p1.recovered_nodes) > 12 else ""))
    print(f"  working set C+     : {len(p1.working_nodes)} nodes (Phase 2 input)")
    print(f"  cutoff             : k={p1.cutoff_k}  reason={p1.cutoff_reason}")
    print(f"  entropy trace      : {[round(h, 4) for h in p1.entropy_trace]}")
    print(f"  mass trace         : {[round(m, 4) for m in p1.mass_trace]}")

    print(f"\n── Phase 2 (Vector-Guided Beam Search) {'─' * 39}")
    print(f"  reasoning paths B  : {len(p2.paths)}")
    for i, path in enumerate(p2.paths, start=1):
        print(f"  [{i}] score={path.cumulative_log_score:+.4f}  {path.render()}")

    print(f"\n── LLM context block (fed as {{paths}} in the answer prompt) {'─' * 18}")
    print(paths_block if paths_block else "  <empty — no paths retrieved>")

    print(f"\n── Full user message that WOULD be sent to the LLM {'─' * 27}")
    print(answer_prompts.USER_TEMPLATE.format(question=query, paths=paths_block))
    print(f"{'=' * 78}\n")


def _as_json(query: str, gold: str | None, result, paths_block: str) -> None:
    p1, p2 = result.phase1, result.phase2
    print(json.dumps({
        "question": query,
        "gold_answer": gold,
        "phase1": {
            "seeds": [str(s) for s in p1.seeds],
            "candidate_nodes": [str(n) for n in p1.candidate_nodes],
            "recovered_nodes": [str(n) for n in p1.recovered_nodes],
            "working_nodes": [str(n) for n in p1.working_nodes],
            "cutoff_k": p1.cutoff_k,
            "cutoff_reason": p1.cutoff_reason,
            "entropy_trace": p1.entropy_trace,
            "mass_trace": p1.mass_trace,
        },
        "phase2": {
            "paths": [path.to_dict() for path in p2.paths],
            "paths_rendered": [path.render() for path in p2.paths],
        },
        "llm_context_block": paths_block,
        "stats": result.stats,
    }, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Inspect retrieval output before the answer LLM call.")
    parser.add_argument("--query", type=str, default=None, help="Ad-hoc question (overrides --split/--index).")
    parser.add_argument("--split", choices=["tuning", "full"], default="full")
    parser.add_argument("--index", type=int, default=0, help="Dataset question index when --query is absent.")
    parser.add_argument("--graph-path", type=str, required=True, help="Path to the built graph pickle.")
    parser.add_argument("--num-seeds", type=int, default=SeedConfig().num_seeds, help="|S|, seeds per query.")
    parser.add_argument("--top-b", type=int, default=None, help="Cap on paths shown in the LLM block.")
    parser.add_argument("--json", action="store_true", help="Emit a JSON dump instead of pretty text.")
    args = parser.parse_args()

    graph_path = Path(args.graph_path)
    if not graph_path.exists():
        raise FileNotFoundError(f"Graph not found at {graph_path}.")

    query, gold = _resolve_query(args)

    logger.info(f"[inspect] Model  : {settings.llm_model}  (keyword extraction only)")
    logger.info(f"[inspect] Graph  : {graph_path}")
    logger.info(f"[inspect] Query  : {query}\n")

    graph = NetworkXGraphAdapter(load_graph(graph_path))
    embedder = get_embedder()
    seed_retriever = SeedRetriever(embedder, config=SeedConfig(num_seeds=args.num_seeds))
    retriever = HybridRetriever(embedder=embedder, seed_retriever=seed_retriever)

    result = retriever.retrieve(query=query, seeds=None, graph=graph)

    paths = result.paths if args.top_b is None else result.paths[: args.top_b]
    paths_block = _serialize_paths([p.render() for p in paths])

    (_as_json if args.json else _pretty)(query, gold, result, paths_block)


if __name__ == "__main__":
    main()
