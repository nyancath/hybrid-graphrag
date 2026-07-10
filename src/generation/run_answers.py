"""
run_answers.py
==============
End-to-end answer generation over HotpotQA (paper §III-A → §III-C).

For each question it runs the full pipeline once:

    question ──▶ SeedRetriever ──▶ HybridRetriever ──▶ generate_answer ──▶ JSONL

The graph is loaded once and reused across all questions (the paper builds a
single triplet graph and queries it independently per question). Seeds are
derived from each query by the SeedRetriever (LLM keywords + Eq. 1), so the
retriever is called with ``seeds=None``.

Output:
  Writes JSONL to: {data_dir}/hotpotqa/answers/
  Record format:
    {
        "qid":              str,        — HotpotQA question ID
        "question":         str,
        "type":             str | None, — "bridge" / "comparison"
        "level":            str | None,
        "gold_answer":      str | None, — HotpotQA gold answer
        "generated_answer": str,
        "rationale":        str,
        "seeds":            list[str],  — derived seed set S
        "num_paths":        int,
        "paths":            list[str],  — rendered reasoning chains (provenance)
        "stats":            dict        — merged phase1/phase2 telemetry
    }

Checkpoint / resume:
  Resume is automatic. If the output JSONL already exists, completed ``qid``s are
  read from disk and skipped on the next run. The file is line-buffered so an
  interrupt never tears a partially-written record. Use ``--restart`` to wipe.

Usage:
    generate-answers --split tuning
    generate-answers --split tuning --samples 3        # quick smoke test
    generate-answers --samples 10                      # matches graph_10.pkl
    generate-answers --split tuning --restart          # wipe checkpoint
"""

import json
import argparse
from pathlib import Path

from tqdm import tqdm

from src.settings import settings
from src.logger import get_logger
from src.loaders.hotpotqa_loader import load_questions
from src.build_graph.graph_builder import load_graph
from src.graph import NetworkXGraphAdapter
from src.clients.embedder import get_embedder
from src.clients.extractor import get_extractor_client
from src.seeds import SeedConfig, SeedRetriever
from src.retriever import HybridRetriever
from src.generation.answer_generator import generate_answer

logger = get_logger(__name__)


# ── Checkpoint / resume ────────────────────────────────────────────────────────

def _load_done_qids(out_path: Path) -> set[str]:
    """Read an existing answers JSONL and return the set of completed ``qid``s.

    Malformed or partial lines (e.g. from a Ctrl+C mid-write) are silently
    skipped — the next run re-attempts those questions.

    Args:
        out_path: path to the JSONL that may already contain completed records.

    Returns:
        Set of qids to skip. Empty set if the file does not exist.
    """
    if not out_path.exists():
        return set()
    done: set[str] = set()
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["qid"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return done


# ── Main generation loop ───────────────────────────────────────────────────────

def run_generation(
    questions: list[dict],
    retriever: HybridRetriever,
    adapter: NetworkXGraphAdapter,
    out_path: Path,
    *,
    top_b: int | None = None,
    restart: bool = False,
) -> None:
    """Retrieve + generate an answer for every question, writing one JSONL record each.

    A per-question ``try/except`` keeps one failing question (bad seeds, LLM
    error after retries, …) from aborting the whole batch — the failure is
    logged and the record is skipped, so a later resume re-attempts it.

    Args:
        questions: HotpotQA sample dicts (from :func:`load_questions`).
        retriever: configured :class:`HybridRetriever` (seeds derived per query).
        adapter: graph adapter over the full built graph V.
        out_path: JSONL destination.
        top_b: cap on paths fed to the generator (``None`` ⇒ all B).
        restart: wipe any existing checkpoint before running.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if restart and out_path.exists():
        out_path.unlink()

    done = _load_done_qids(out_path)
    if done:
        logger.info(f"[answer-gen] Resuming — {len(done)} question(s) already done")

    client = get_extractor_client()

    mode = "a" if out_path.exists() else "w"
    # buffering=1 → line-buffered; Ctrl+C never tears a record.
    with open(out_path, mode, encoding="utf-8", buffering=1) as f:
        for q in tqdm(questions, desc="Generating"):
            qid = q["id"]
            if qid in done:
                continue

            question = q["question"]
            try:
                result = retriever.retrieve(query=question, seeds=None, graph=adapter)
                ans = generate_answer(question, result, top_b=top_b, client=client)
            except Exception as e:  # noqa: BLE001 — batch resilience; resume retries
                logger.warning(f"[answer-gen] {qid}: {type(e).__name__}: {e}")
                continue

            raw_paths = result.paths if top_b is None else result.paths[:top_b]
            record = {
                "qid": qid,
                "question": question,
                "type": q.get("type"),
                "level": q.get("level"),
                "gold_answer": q.get("answer"),
                "generated_answer": ans.answer,
                "rationale": ans.rationale,
                "seeds": [str(s) for s in result.phase1.seeds],
                "num_paths": len(ans.paths_rendered),
                "paths": ans.paths_rendered,
                "path_nodes": [list(p.nodes) for p in raw_paths],
                "stats": result.stats,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            done.add(qid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["tuning", "full"],
        default="tuning",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Override: use only first N questions (also selects graph_N.pkl)",
    )
    parser.add_argument(
        "--graph-path",
        type=str,
        default=None,
        help="Path to the built graph pickle. Defaults to graph{suffix}.pkl.",
    )
    parser.add_argument(
        "--out-path",
        type=str,
        default=None,
        help="Path to the answers JSONL. Defaults to answers{suffix}.jsonl.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=SeedConfig().num_seeds,
        help="|S|, number of seed nodes per query.",
    )
    parser.add_argument(
        "--top-b",
        type=int,
        default=None,
        help="Cap on reasoning paths fed to the generator (default: all B).",
    )
    parser.add_argument("--restart", action="store_true")
    args = parser.parse_args()

    # Suffix mirrors build-graph so the default graph path lines up with what
    # build-graph produced (graph_tuning.pkl / graph_full.pkl / graph_N.pkl).
    suffix = f"_{args.samples}" if args.samples else f"_{args.split}"

    graph_path = (
        Path(args.graph_path)
        if args.graph_path
        else settings.data_dir / "hotpotqa" / "graph" / f"graph{suffix}.pkl"
    )
    out_path = (
        Path(args.out_path)
        if args.out_path
        else settings.data_dir / "hotpotqa" / "answers" / f"answers{suffix}.jsonl"
    )

    if not graph_path.exists():
        build_hint = (
            f"build-graph --samples {args.samples}"
            if args.samples
            else f"build-graph --split {args.split}"
        )
        raise FileNotFoundError(
            f"Graph not found at {graph_path}. Run `{build_hint}` first "
            f"(or pass --graph-path)."
        )

    questions = load_questions(split=args.split)
    if args.samples is not None:
        questions = questions[: max(1, args.samples)]

    logger.info(f"[answer-gen] Model     : {settings.llm_model}")
    logger.info(f"[answer-gen] Endpoint  : {settings.llm_base_url}")
    logger.info(f"[answer-gen] Graph     : {graph_path}")
    logger.info(f"[answer-gen] Questions : {len(questions)}")
    logger.info(f"[answer-gen] Seeds |S| : {args.num_seeds}")
    logger.info(f"[answer-gen] Output    : {out_path}\n")

    graph = load_graph(graph_path)
    adapter = NetworkXGraphAdapter(graph)

    embedder = get_embedder()
    seed_retriever = SeedRetriever(embedder, config=SeedConfig(num_seeds=args.num_seeds))
    retriever = HybridRetriever(embedder=embedder, seed_retriever=seed_retriever)

    run_generation(
        questions,
        retriever,
        adapter,
        out_path,
        top_b=args.top_b,
        restart=args.restart,
    )

    logger.info("\n[answer-gen] Done.")


if __name__ == "__main__":
    main()
