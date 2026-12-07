"""Retrieval evaluation: hit rate@k and MRR for each retrieval mode on a labeled question set.

Each question lists its relevant sources as "doc_id:section". A retrieved chunk counts as relevant
when it comes from that document and that section or one of its subsections (70 matches 70.1).
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from claims_intel.config import ARTIFACTS_DIR
from claims_intel.rag.retrieve import MODES, Retriever

QUESTIONS_PATH = Path(__file__).resolve().parent / "eval_questions.jsonl"


def is_relevant(chunk: dict, targets: list[str]) -> bool:
    for t in targets:
        doc, _, section = t.partition(":")
        if chunk["doc_id"] == doc and (chunk["section"] == section or chunk["section"].startswith(section + ".")):
            return True
    return False


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(retriever: Retriever, questions: list[dict], modes=MODES, k: int = 10) -> dict:
    report = {}
    for mode in modes:
        ranks, latencies = [], []
        for q in questions:
            hits = retriever.search(q["question"], k=k, mode=mode)
            latencies.append(hits[0]["latency_ms"] if hits else 0.0)
            rank = next((h["rank"] for h in hits if is_relevant(h, q["relevant"])), None)
            ranks.append(rank)
        n = len(ranks)
        report[mode] = {
            "hit@1": sum(r is not None and r <= 1 for r in ranks) / n,
            "hit@3": sum(r is not None and r <= 3 for r in ranks) / n,
            "hit@5": sum(r is not None and r <= 5 for r in ranks) / n,
            "mrr@10": sum(1 / r for r in ranks if r) / n,
            "median_latency_ms": statistics.median(latencies),
            "misses_at_5": [q["question"] for q, r in zip(questions, ranks) if r is None or r > 5],
        }
    return report


def main() -> None:
    questions = load_questions()
    retriever = Retriever()
    retriever.search("warm up", mode="hybrid_rerank")  # load models before timing
    report = {"n_questions": len(questions), "modes": evaluate(retriever, questions)}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "rag_eval.json").write_text(json.dumps(report, indent=2))
    print(f"{len(questions)} questions")
    print(f"{'mode':15s} {'hit@1':>6s} {'hit@3':>6s} {'hit@5':>6s} {'MRR':>6s} {'ms':>7s}")
    for mode, m in report["modes"].items():
        print(f"{mode:15s} {m['hit@1']:6.1%} {m['hit@3']:6.1%} {m['hit@5']:6.1%} {m['mrr@10']:6.3f} {m['median_latency_ms']:7.1f}")
    for q in report["modes"]["hybrid_rerank"]["misses_at_5"]:
        print("  miss:", q)


if __name__ == "__main__":
    main()
