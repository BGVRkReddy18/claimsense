"""Hybrid retrieval: BM25 + dense (FAISS) fused with reciprocal rank fusion, then cross-encoder reranking.

Models run on ONNX Runtime via fastembed (no PyTorch), which keeps the API small enough for a 512 MB host.
"""
from __future__ import annotations

import os
import re
import time
from functools import cached_property

import numpy as np

from claims_intel.config import DATA_DIR
from claims_intel.rag.ingest import load_chunks

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_PATH = DATA_DIR / "rag" / "dense.faiss"
# Without the memory arena ONNX Runtime frees activation buffers after each call instead of keeping them;
# with small batches this keeps the API under a 512 MB instance limit at a small latency cost.
ONNX_OPTS = {"enable_cpu_mem_arena": False}
RERANK_BATCH = 4
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
# Reranking costs ~1 s per query on a laptop CPU and far more on a fractional-CPU free host, so it can be
# switched off (RAG_RERANK=0); search then defaults to plain hybrid retrieval.
DEFAULT_MODE = "hybrid_rerank" if os.environ.get("RAG_RERANK", "1") == "1" else "hybrid"


def tokenize(text: str) -> list[str]:
    # Keep codes such as "co-29", "97110" and "70.1" as single tokens.
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL, **ONNX_OPTS)


def embed(model, texts: list[str]) -> np.ndarray:
    emb = np.asarray(list(model.embed(texts, batch_size=32)), dtype=np.float32)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def build_index() -> int:
    import faiss

    chunks = load_chunks()
    emb = embed(_embedder(), [c["text"] for c in chunks])
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine similarity
    index.add(np.asarray(emb, dtype=np.float32))
    faiss.write_index(index, str(INDEX_PATH))
    return index.ntotal


class Retriever:
    def __init__(self):
        import faiss
        from rank_bm25 import BM25Okapi

        self.chunks = load_chunks()
        self.index = faiss.read_index(str(INDEX_PATH))
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError("dense index is stale; rebuild it with `python -m claims_intel.rag.build`")
        self.embedder = _embedder()
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    @cached_property
    def reranker(self):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        model = TextCrossEncoder(RERANK_MODEL, **ONNX_OPTS)
        # Passages are truncated to 256 tokens: the heading and opening lines carry most of the signal,
        # and attention cost grows with length.
        model.model.tokenizer.enable_truncation(max_length=256)
        return model

    def dense(self, query: str, k: int) -> list[int]:
        return self._dense(query, k)[0]

    def _dense(self, query: str, k: int) -> tuple[list[int], float]:
        """Top-k chunk ids and the best cosine similarity (an out-of-scope signal when not reranking)."""
        q = embed(self.embedder, [QUERY_PREFIX + query])
        sims, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i >= 0], float(sims[0][0])

    def sparse(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:k]]

    @staticmethod
    def fuse(*rankings: list[int], k: int = 60) -> list[int]:
        """Reciprocal rank fusion: robust to the two retrievers' incomparable score scales."""
        score: dict[int, float] = {}
        for ranking in rankings:
            for rank, i in enumerate(ranking):
                score[i] = score.get(i, 0.0) + 1.0 / (k + rank + 1)
        return sorted(score, key=score.get, reverse=True)

    def search(self, query: str, k: int = 5, mode: str | None = None, candidates: int = 20) -> list[dict]:
        mode = mode or DEFAULT_MODE
        t0 = time.perf_counter()
        dense_sim = None
        if mode == "bm25":
            ids, scores = self.sparse(query, k), None
        elif mode == "dense":
            ids, scores = self.dense(query, k), None
        elif mode in ("hybrid", "hybrid_rerank"):
            dense_ids, dense_sim = self._dense(query, candidates)
            ids = self.fuse(dense_ids, self.sparse(query, candidates))[:candidates]
            scores = None
            if mode == "hybrid_rerank":
                s = np.asarray(list(self.reranker.rerank(query, [self.chunks[i]["text"] for i in ids],
                                                      batch_size=RERANK_BATCH)))
                order = np.argsort(-s)
                ids, scores = [ids[j] for j in order], [float(s[j]) for j in order]
            ids = ids[:k]
        else:
            raise ValueError(f"mode must be one of {MODES}")
        ms = (time.perf_counter() - t0) * 1000
        return [
            {**self.chunks[i], "rank": r + 1, "score": scores[r] if scores else None, "dense_sim": dense_sim,
             "latency_ms": round(ms, 1)}
            for r, i in enumerate(ids)
        ]
