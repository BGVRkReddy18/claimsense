"""Build a grounded-QA fine-tuning set with a teacher LLM.

1. Sample knowledge-base chunks, excluding every section used by the retrieval eval set (no test leakage).
2. The teacher writes a realistic billing question for each chunk.
3. Retrieve context for that question exactly as production does; make sure the source chunk is present.
4. The teacher answers from that context with [n] citations. Keep only answers that cite the source chunk.
5. Add unanswerable examples: a question paired with context retrieved for an unrelated question;
   the target is the exact refusal sentence.
"""
from __future__ import annotations

import argparse
import json
import random
import re

from claims_intel.config import DATA_DIR
from claims_intel.finetune.llm import generate, load
from claims_intel.rag.evaluate import is_relevant, load_questions
from claims_intel.rag.generate import REFUSAL, build_messages
from claims_intel.rag.ingest import load_chunks
from claims_intel.rag.retrieve import Retriever

OUT_DIR = DATA_DIR / "finetune"

QUESTION_SYSTEM = (
    "You write realistic questions that a medical billing or claims specialist would ask a knowledge assistant."
)
QUESTION_USER = (
    "Passage from {doc_title}, section {section} ({section_title}):\n{text}\n\n"
    "Write ONE specific question that this passage answers. The question must be answerable from the passage "
    "alone, must not mention 'the passage', the manual or section numbers, and should sound like a busy billing "
    "specialist. Return only the question."
)


def cited_numbers(text: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", text)}


def clean_question(q: str) -> str | None:
    q = q.strip().strip('"').strip()
    q = re.sub(r"^(question:\s*)", "", q, flags=re.I).split("\n")[0].strip()
    return q if q.endswith("?") and 5 <= len(q.split()) <= 40 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--n", type=int, default=900, help="chunks to sample")
    ap.add_argument("--k", type=int, default=3, help="passages per context, as in production")
    ap.add_argument("--unanswerable-rate", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-filter", action="store_true", help="keep answers that miss the source (smoke tests only)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    eval_targets = [t for q in load_questions() for t in q["relevant"]]
    pool = [c for c in load_chunks()
            if not is_relevant(c, eval_targets) and (len(c["text"].split()) >= 80 or c["page"] is None)]
    sample = rng.sample(pool, min(args.n, len(pool)))
    print(f"{len(pool)} eligible chunks, sampled {len(sample)}")

    tok, model = load(args.teacher, load_4bit=args.load_4bit)
    raw_q = generate(tok, model, [
        [{"role": "system", "content": QUESTION_SYSTEM},
         {"role": "user", "content": QUESTION_USER.format(**c)}] for c in sample
    ], max_new_tokens=64, batch_size=args.batch_size)
    pairs = [(c, q) for c, q in zip(sample, map(clean_question, raw_q)) if q]
    print(f"{len(pairs)} usable questions")

    retriever = Retriever()
    items = []
    for chunk, q in pairs:
        passages = retriever.search(q, k=args.k)
        pos = next((i for i, p in enumerate(passages) if p["chunk_id"] == chunk["chunk_id"]), None)
        if pos is None:  # put the source in a random slot so the model learns to find it anywhere
            pos = rng.randrange(args.k)
            passages[pos] = chunk
        items.append({"chunk": chunk, "question": q, "passages": passages, "source_n": pos + 1})

    answers = generate(tok, model, [build_messages(it["question"], it["passages"]) for it in items],
                       max_new_tokens=300, batch_size=args.batch_size)

    examples, dropped = [], 0
    for it, a in zip(items, answers):
        nums = cited_numbers(a)
        bad = REFUSAL in a or it["source_n"] not in nums or not nums <= set(range(1, args.k + 1))
        if bad and not args.no_filter:
            dropped += 1
            continue
        examples.append({
            "messages": build_messages(it["question"], it["passages"]) + [{"role": "assistant", "content": a}],
            "meta": {"type": "answerable", "source": it["chunk"]["chunk_id"], "source_n": it["source_n"]},
        })
    print(f"kept {len(examples)} answerable examples, dropped {dropped} that did not cite the source")

    n_unans = int(len(examples) * args.unanswerable_rate / (1 - args.unanswerable_rate))
    for _ in range(n_unans * 3):
        if n_unans == 0:
            break
        a, b = rng.sample(items, 2)
        if a["chunk"]["doc_id"] == b["chunk"]["doc_id"]:
            continue
        if any(p["doc_id"] == a["chunk"]["doc_id"] for p in b["passages"]):
            continue
        examples.append({
            "messages": build_messages(a["question"], b["passages"]) + [{"role": "assistant", "content": REFUSAL}],
            "meta": {"type": "unanswerable", "source": a["chunk"]["chunk_id"]},
        })
        n_unans -= 1

    rng.shuffle(examples)
    n_val = max(1, len(examples) // 10)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("val", examples[:n_val]), ("train", examples[n_val:])):
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    kinds = [e["meta"]["type"] for e in examples]
    print(f"wrote {len(examples) - n_val} train / {n_val} val to {OUT_DIR} "
          f"({kinds.count('answerable')} answerable, {kinds.count('unanswerable')} unanswerable)")


if __name__ == "__main__":
    main()
