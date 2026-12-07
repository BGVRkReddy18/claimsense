# Backend image for Render (free 512 MB instance) or any container host.
# No PyTorch: the retrieval models run on ONNX Runtime (fastembed), which keeps memory low.
# The build reproduces everything from source: synthetic data, features, models and the RAG index.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable install keeps data/ and artifacts/ under /app (paths resolve from the source tree).
RUN pip install -e ".[serve,rag]"

RUN python -m claims_intel.data.generate \
    && python -m claims_intel.data.pipeline \
    && python -m claims_intel.models.train \
    && python -m claims_intel.rag.download \
    && python -m claims_intel.rag.build \
    && python -c "from claims_intel.rag.retrieve import Retriever; Retriever().search('warm up', mode='hybrid')"

# Evaluation results for the Models page: retrieval in every mode, and cited answers both with the
# reranker and without it (the mode this server runs in).
RUN python -m claims_intel.rag.evaluate \
    && python -m claims_intel.finetune.evaluate_llm --backend extractive --label extractive \
    && RAG_RERANK=0 python -m claims_intel.finetune.evaluate_llm --backend extractive --label extractive_norerank

# Run as an unprivileged user.
RUN useradd -m -u 1000 app && chown -R app /app
USER app

# Render sets PORT; 7860 is the default for local runs.
# RAG_RERANK=0: the free instance has 0.1 CPU, too little for the cross-encoder; abstention then uses
# dense similarity. MALLOC_ARENA_MAX limits glibc heap fragmentation on a small-memory host.
ENV RAG_LLM_BACKEND=extractive \
    RAG_RERANK=0 \
    MALLOC_ARENA_MAX=2 \
    CORS_ORIGINS=http://localhost:3000 \
    PORT=7860
EXPOSE 7860
CMD ["sh", "-c", "uvicorn claims_intel.api.main:app --host 0.0.0.0 --port ${PORT}"]
