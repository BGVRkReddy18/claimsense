"""Evaluate grounded answering: citation quality on answerable questions, abstention on unanswerable ones.

Context comes from the production retriever (hybrid + rerank, top k). Metrics on answerable questions are
computed over those whose retrieved context contains a relevant passage, so retrieval misses are not
blamed on the generator.

  python -m claims_intel.finetune.evaluate_llm --backend hf --base Qwen/Qwen2.5-1.5B-Instruct --label base
  python -m claims_intel.finetune.evaluate_llm --backend hf --base ... --adapter artifacts/lora-... --label lora
  python -m claims_intel.finetune.evaluate_llm --backend extractive --label extractive
  python -m claims_intel.finetune.evaluate_llm --compare
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from claims_intel.config import ARTIFACTS_DIR
from claims_intel.rag.evaluate import is_relevant, load_questions
from claims_intel.rag.generate import REFUSAL, build_messages, extractive_answer

UNANSWERABLE_PATH = Path(__file__).resolve().parent / "unanswerable_questions.jsonl"


def refused(text: str) -> bool:
    return REFUSAL.lower().rstrip(".") in text.lower() or "could not find" in text.lower()


def score(answerable: list[dict], unanswerable: list[dict], k: int) -> dict:
    grounded = [r for r in answerable if r["retrieved_relevant"]]
    n_cited = sum(len(r["cited"]) for r in grounded)
    return {
        "n_answerable": len(answerable),
        "n_grounded": len(grounded),
        "n_unanswerable": len(unanswerable),
        # Answered with at least one valid citation.
        "citation_rate": sum(bool(r["cited"]) and not r["refused"] for r in grounded) / max(1, len(grounded)),
        # At least one cited passage is a relevant one.
        "cites_relevant": sum(r["cites_relevant"] for r in grounded) / max(1, len(grounded)),
        # Share of all citations that point to a relevant passage.
        "citation_precision": sum(r["n_relevant_cited"] for r in grounded) / max(1, n_cited),
        "invalid_citation_rate": sum(r["invalid_citation"] for r in answerable) / max(1, len(answerable)),
        "false_refusal_rate": sum(r["refused"] for r in grounded) / max(1, len(grounded)),
        "correct_abstention_rate": sum(r["refused"] for r in unanswerable) / max(1, len(unanswerable)),
        "answered_with_citation_when_unanswerable": sum(bool(r["cited"]) and not r["refused"] for r in unanswerable)
        / max(1, len(unanswerable)),
        "avg_answer_words": sum(len(r["output"].split()) for r in answerable) / max(1, len(answerable)),
        "k": k,
    }


def run(args) -> None:
    from claims_intel.rag.retrieve import DEFAULT_MODE, Retriever

    answerable_q = load_questions()
    unanswerable_q = [json.loads(line) for line in UNANSWERABLE_PATH.open(encoding="utf-8")]
    if args.limit:
        answerable_q, unanswerable_q = answerable_q[:args.limit], unanswerable_q[:args.limit]
    retriever = Retriever()
    contexts = [retriever.search(q["question"], k=args.k) for q in answerable_q + unanswerable_q]
    questions = [q["question"] for q in answerable_q + unanswerable_q]

    t0 = time.perf_counter()
    if args.backend == "extractive":
        outputs = [extractive_answer(q, c) for q, c in zip(questions, contexts)]
    else:
        from claims_intel.finetune.llm import generate, load

        tok, model = load(args.base, args.adapter, load_4bit=args.load_4bit)
        outputs = generate(tok, model, [build_messages(q, c) for q, c in zip(questions, contexts)],
                           max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
    seconds_per_question = (time.perf_counter() - t0) / len(questions)

    records = []
    for i, (q, ctx, out) in enumerate(zip(questions, contexts, outputs)):
        nums = [int(n) for n in re.findall(r"\[(\d+)\]", out)]
        valid = sorted({n for n in nums if 1 <= n <= len(ctx)})
        is_answerable = i < len(answerable_q)
        relevant = answerable_q[i]["relevant"] if is_answerable else []
        rel_positions = {n for n, p in enumerate(ctx, 1) if is_relevant(p, relevant)}
        records.append({
            "question": q,
            "answerable": is_answerable,
            "output": out,
            "cited": valid,
            "invalid_citation": any(n not in valid for n in nums),
            "refused": refused(out),
            "retrieved_relevant": bool(rel_positions),
            "cites_relevant": bool(rel_positions & set(valid)),
            "n_relevant_cited": len(rel_positions & set(valid)),
            "context": [p["chunk_id"] for p in ctx],
        })

    report = score([r for r in records if r["answerable"]], [r for r in records if not r["answerable"]], args.k)
    report.update(label=args.label, backend=args.backend, base=args.base, adapter=args.adapter,
                  retrieval_mode=DEFAULT_MODE, seconds_per_question=round(seconds_per_question, 2))
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ARTIFACTS_DIR / f"llm_eval_{args.label}.json"
    out_path.write_text(json.dumps({"metrics": report, "records": records}, indent=2))
    print(json.dumps(report, indent=2))
    print(f"saved {out_path}")


def compare() -> None:
    rows = [json.loads(p.read_text())["metrics"] for p in sorted(ARTIFACTS_DIR.glob("llm_eval_*.json"))]
    cols = ["citation_rate", "cites_relevant", "citation_precision", "invalid_citation_rate",
            "false_refusal_rate", "correct_abstention_rate", "seconds_per_question"]
    print(f"{'label':12s}" + "".join(f"{c[:22]:>24s}" for c in cols))
    for r in rows:
        print(f"{r['label']:12s}" + "".join(
            f"{r[c]:>24.2f}" if c == "seconds_per_question" else f"{r[c]:>24.1%}" for c in cols))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["hf", "extractive"], default="hf")
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default="base")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0, help="for smoke tests")
    ap.add_argument("--compare", action="store_true", help="print a table of all saved evaluations")
    args = ap.parse_args()
    compare() if args.compare else run(args)


if __name__ == "__main__":
    main()
