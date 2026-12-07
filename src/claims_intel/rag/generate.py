"""Grounded answer generation with citations.

Backends (env RAG_LLM_BACKEND):
  hf         - local Hugging Face model (RAG_HF_MODEL, default Qwen/Qwen2.5-0.5B-Instruct; a LoRA adapter
               can be applied with RAG_LORA_ADAPTER)
  openai     - any OpenAI-compatible server: Ollama, vLLM, TGI or a hosted endpoint
               (RAG_LLM_BASE_URL, RAG_LLM_MODEL, RAG_LLM_API_KEY)
  extractive - no LLM: return the passage sentences that best match the question (default, always available)
"""
from __future__ import annotations

import os
import re
import time
from functools import lru_cache

from claims_intel.rag.retrieve import tokenize

REFUSAL = "I could not find this in the knowledge base."

SYSTEM_PROMPT = (
    "You are a medical billing assistant for claims specialists. Answer the question using ONLY the "
    "numbered context passages. Cite every fact with its passage number in square brackets, like [2]. "
    "Be concise and practical: state the rule, then what the specialist should do. If the passages do not "
    f"contain the answer, reply exactly: {REFUSAL} Never invent codes, deadlines or rules."
)


def format_context(passages: list[dict], max_words: int = 220) -> str:
    blocks = []
    for i, p in enumerate(passages, 1):
        words = p["text"].split()
        text = " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")
        blocks.append(f"[{i}] {p['doc_title']}, section {p['section']} ({p['section_title']}):\n{text}")
    return "\n\n".join(blocks)


def build_messages(question: str, passages: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{format_context(passages)}\n\nQuestion: {question}"},
    ]


# Cross-encoder score below which the best passage is treated as unrelated to the question.
# Chosen from the score distributions of answerable vs out-of-scope eval questions
# (lowest answerable top score 2.3; 18 of 20 out-of-scope questions score below 1.0).
ABSTAIN_SCORE = float(os.environ.get("RAG_ABSTAIN_SCORE", "1.0"))
# Without reranking, the query's best cosine similarity to any chunk is the signal instead. 0.69 gives the
# same trade-off on the eval sets: 90% correct abstention, 4% false refusals (tuned on those sets).
ABSTAIN_DENSE_SIM = float(os.environ.get("RAG_ABSTAIN_DENSE_SIM", "0.69"))

STOPWORDS = {"the", "a", "an", "of", "to", "for", "is", "what", "how", "do", "does", "i", "and", "in", "are",
             "my", "can", "be", "should", "when", "which", "why", "it", "on", "with", "me"}


def extractive_answer(question: str, passages: list[dict], max_sentences: int = 3,
                      min_score: float | None = ABSTAIN_SCORE) -> str:
    """Pick the passage sentences that best match the question, favouring the top-ranked passage."""
    top = passages[0].get("score") if passages else None
    if not passages or (min_score is not None and top is not None and top < min_score):
        return REFUSAL
    sim = passages[0].get("dense_sim")
    if min_score is not None and top is None and sim is not None and sim < ABSTAIN_DENSE_SIM:
        return REFUSAL
    q = set(tokenize(question)) - STOPWORDS
    scored = []
    for i, p in enumerate(passages, 1):
        body = p["text"].split("\n", 1)[-1]
        for s in re.split(r"(?<=[.!?])\s+", body):
            overlap = len(q & set(tokenize(s)))
            if overlap and 6 <= len(s.split()) <= 70:
                # Rank matters: the reranker's first passage is usually the answer.
                scored.append((overlap / (len(q) or 1) + (0.35 if i == 1 else 0.0), i, s.strip()))
    if not scored:
        return REFUSAL
    scored.sort(reverse=True)
    best_score = scored[0][0]
    keep = [x for x in scored if x[0] >= 0.6 * best_score][:max_sentences]
    keep.sort(key=lambda x: (x[1], passages[x[1] - 1]["text"].find(x[2])))  # reading order
    return " ".join(f"{s} [{i}]" for _, i, s in keep)


@lru_cache(maxsize=1)
def _hf_pipeline(model_name: str, adapter: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def hf_generate(messages: list[dict], max_new_tokens: int = 256) -> str:
    import torch

    model_name = os.environ.get("RAG_HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
    tok, model = _hf_pipeline(model_name, os.environ.get("RAG_LORA_ADAPTER") or None)
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def openai_compatible_generate(messages: list[dict], max_tokens: int = 400) -> str:
    import httpx

    base = os.environ.get("RAG_LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    r = httpx.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {os.environ.get('RAG_LLM_API_KEY', 'none')}"},
        json={"model": os.environ.get("RAG_LLM_MODEL", "qwen2.5:1.5b-instruct"), "messages": messages,
              "temperature": 0, "max_tokens": max_tokens},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def answer(question: str, passages: list[dict], backend: str | None = None) -> dict:
    backend = backend or os.environ.get("RAG_LLM_BACKEND", "extractive")
    t0 = time.perf_counter()
    if backend == "hf":
        text = hf_generate(build_messages(question, passages))
    elif backend == "openai":
        text = openai_compatible_generate(build_messages(question, passages))
    elif backend == "extractive":
        text = extractive_answer(question, passages)
    else:
        raise ValueError(f"unknown backend {backend}")
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 0 < int(n) <= len(passages)})
    return {"answer": text, "backend": backend, "cited": cited,
            "generation_ms": round((time.perf_counter() - t0) * 1000, 1)}
