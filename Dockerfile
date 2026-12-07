# Backend image for Hugging Face Spaces (Docker SDK) or any container host.
# The build reproduces everything from source: synthetic data, features, models and the RAG index.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable install keeps data/ and artifacts/ under /app (paths resolve from the source tree).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -e ".[serve,rag,llm]"

RUN python -m claims_intel.data.generate \
    && python -m claims_intel.data.pipeline \
    && python -m claims_intel.models.train \
    && python -m claims_intel.rag.download \
    && python -m claims_intel.rag.build \
    && python -c "from claims_intel.rag.retrieve import Retriever; Retriever().search('warm up')"

# Spaces run the container as uid 1000.
RUN useradd -m -u 1000 app && chown -R app /app
USER app

ENV RAG_LLM_BACKEND=extractive \
    CORS_ORIGINS=http://localhost:3000
EXPOSE 7860
CMD ["uvicorn", "claims_intel.api.main:app", "--host", "0.0.0.0", "--port", "7860"]
