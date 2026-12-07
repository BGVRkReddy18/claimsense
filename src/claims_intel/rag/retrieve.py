"""Hybrid retrieval: BM25 + dense (FAISS) fused with reciprocal rank fusion, then cross-encoder reranking."""
from __future__ import annotations

import re
import time
from functools import cached_property

import numpy as np

from claims_intel.config import DATA_DIR
from claims_intel.rag.ingest import load_chunks

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
INDEX_PATH = DATA_DIR / "rag" / "dense.faiss"
MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    # Keep codes such as "co-29", "97110" and "70.1" as single tokens.
    return re.findall(r"[a-z0-9]+(?:[.-][a-z0-9]+)*", text.lower())


def build_index() -> int:
    import faiss
    from sentence_transformers import SentenceTransformer

    chunks = load_chunks()
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode([c["text"] for c in chunks], batch_size=32,
                       normalize_embeddings=True, show_progress_bar=True)
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine similarity
    index.add(np.asarray(emb, dtype=np.float32))
    faiss.write_index(index, str(INDEX_PATH))
    return index.ntotal


class Retriever:
    def __init__(self):
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer

        self.chunks = load_chunks()
        self.index = faiss.read_index(str(INDEX_PATH))
        if self.index.ntotal != len(self.chunks):
            raise RuntimeError("dense index is stale; rebuild it with `python -m claims_intel.rag.build`")
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder

        # Passages are truncated to 256 tokens: the heading and opening lines carry most of the signal,
        # and attention cost grows with length.
        return CrossEncoder(RERANK_MODEL, max_length=256)

    def dense(self, query: str, k: int) -> list[int]:
        q = self.embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(q, dtype=np.float32), k)
        return [int(i) for i in ids[0] if i >= 0]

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

    def search(self, query: str, k: int = 5, mode: str = "hybrid_rerank", candidates: int = 20) -> list[dict]:
        t0 = time.perf_counter()
        if mode == "bm25":
            ids, scores = self.sparse(query, k), None
        elif mode == "dense":
            ids, scores = self.dense(query, k), None
        elif mode in ("hybrid", "hybrid_rerank"):
            ids = self.fuse(self.dense(query, candidates), self.sparse(query, candidates))[:candidates]
            scores = None
            if mode == "hybrid_rerank":
                s = self.reranker.predict([(query, self.chunks[i]["text"]) for i in ids])
                order = np.argsort(-s)
                ids, scores = [ids[j] for j in order], [float(s[j]) for j in order]
            ids = ids[:k]
        else:
            raise ValueError(f"mode must be one of {MODES}")
        ms = (time.perf_counter() - t0) * 1000
        return [
            {**self.chunks[i], "rank": r + 1, "score": scores[r] if scores else None, "latency_ms": round(ms, 1)}
            for r, i in enumerate(ids)
        ]
