"""Build the RAG knowledge base: chunk documents, then embed them into a FAISS index."""
from collections import Counter

from claims_intel.rag.ingest import build_chunks
from claims_intel.rag.retrieve import build_index


def main() -> None:
    chunks = build_chunks()
    print(f"{len(chunks)} chunks: " + ", ".join(f"{d}={n}" for d, n in Counter(c.doc_id for c in chunks).items()))
    print(f"indexed {build_index()} vectors")


if __name__ == "__main__":
    main()
