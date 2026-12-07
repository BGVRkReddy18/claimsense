# ClaimSense: Healthcare Claims Intelligence

**Predict which insurance claims will be denied before they are submitted, explain why, and answer billing questions with cited sources.**

**Live demo:** [claimsense-red.vercel.app](https://claimsense-red.vercel.app) · **API docs:** [claimsense-se5z.onrender.com/docs](https://claimsense-se5z.onrender.com/docs)
<sub>The API runs on a free instance that sleeps when idle: the first request can take about a minute.</sub>

An end-to-end ML + GenAI system: SQL feature pipeline → gradient-boosted denial model with SHAP explanations → FastAPI service → hybrid RAG assistant over real CMS Medicare manuals → Next.js dashboard. Includes an optional LoRA fine-tuning pipeline for an open-source LLM.

![Overview dashboard](docs/screenshots/overview.png)

## Results

All numbers are measured on held-out data and reproducible with the commands below.

**Denial prediction.** Test set: 26,939 claims submitted after 2025-07-01, a future time window the model never saw.

| Model | ROC-AUC | PR-AUC | Precision @ top 10% | Denials caught @ top 10% | Denied $ caught @ top 10% |
|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.884 | 0.745 | 86.1% | 49.2% | 55.7% |
| **LightGBM** | **0.891** | **0.772** | **90.4%** | **51.7%** | **58.4%** |

Single-claim scoring latency is about 4.5 ms on CPU (model only, about 35 ms through the API including feature lookups).

**Drift.** Test AUC drops from 0.889 (Sep 2025) to 0.862 (Oct 2025), when a payer starts requiring prior authorization for physical therapy. That rule is absent from the training data. The drift is deliberate: it is the test case for the companion monitoring project.

**Retrieval.** 48 labeled questions over 1,577 passages from 7 CMS manual chapters, a payer policy handbook and the CARC denial-code list.

| Method | hit@1 | hit@5 | MRR@10 | Median latency (CPU) |
|---|---|---|---|---|
| Keyword (BM25) | 56% | 83% | 0.679 | 12 ms |
| Vector (bge-small + FAISS) | 73% | 92% | 0.801 | 24 ms |
| Hybrid (reciprocal rank fusion) | 73% | 92% | 0.808 | 30 ms |
| **Hybrid + cross-encoder rerank** | **88%** | **100%** | **0.919** | 1.2 s |

**Grounded answering.** 48 answerable questions plus 20 out-of-scope questions.

| Generator | Cites a relevant passage | Citation precision | Correctly abstains on out-of-scope |
|---|---|---|---|
| Extractive v1 (sentence overlap only) | 91% | 62% | 0% |
| **Extractive v2 (rank-weighted + reranker-score abstention)** | 89% | **81%** | **90%** |

## How it works

```mermaid
flowchart LR
    subgraph Data
        G[Synthetic claims generator<br/>real ICD-10 / CPT / CARC codes] --> R[(Raw CSVs)]
        R --> D[(DuckDB)]
        D -->|SQL window features,<br/>leakage-safe| F[claim_features]
    end
    subgraph ML
        F --> LR[Logistic baseline]
        F --> GB[LightGBM] --> S[SHAP explanations]
    end
    subgraph GenAI
        P[CMS manuals PDF] --> C[Section-aware chunks]
        C --> B[BM25] & V[bge-small + FAISS]
        B & V --> RRF[Rank fusion] --> X[Cross-encoder rerank]
        X --> A[Answer + citations<br/>extractive (default) or local LLM]
    end
    GB & S & A --> API[FastAPI] --> UI[Next.js dashboard]
```

### Engineering decisions worth discussing

- **No leakage in history features.** A claim's outcome is known only after adjudication (up to 30 days), so provider and payer-procedure denial histories use a SQL `RANGE ... INTERVAL 31 DAYS PRECEDING` window. A unit test recomputes them by hand.
- **Training/serving skew test.** The API computes features online from the database; a test scores 300 stored claims through the API path and asserts every feature equals the batch SQL value.
- **Time-based split.** Train before Apr 2025, validate Apr to Jun, test Jul to Dec. A random split would overstate accuracy.
- **Actionable explanations.** Per-claim TreeSHAP contributions are mapped to denial codes and fixes ("Prior authorization required but not obtained → CO-197 → obtain authorization and attach the number").
- **Hybrid retrieval with measured trade-offs.** The reranker raises hit@1 from 73% to 88%. Reranking 20 candidates instead of 30 was 1.5× faster with no quality loss, so 20 is the default.
- **Calibrated abstention.** If the best passage's cross-encoder score is below 1.0, the assistant says it could not find the answer. Out-of-scope abstention goes from 0% to 90% at the cost of 2 points of coverage.
- **Teacher-student LoRA (optional).** Pipeline code for distilling cited answers from Qwen2.5-7B into Qwen2.5-1.5B (loss on answer tokens only, held-out evaluation sections). It needs a GPU and is not part of the deployed app, which uses the extractive generator.

## Screenshots

| Claim risk with what-if editing | Cited billing assistant |
|---|---|
| ![Claim risk](docs/screenshots/claim-risk.png) | ![Assistant](docs/screenshots/assistant.png) |

![Models and evaluation](docs/screenshots/models-evals.png)

## Run it

Requirements: Python 3.11+, Node 20+.

```bash
python -m venv .venv && .venv/Scripts/activate          # source .venv/bin/activate on macOS/Linux
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[serve,rag,llm,dev]"

python -m claims_intel.data.generate      # 101,500 synthetic claims
python -m claims_intel.data.pipeline      # DuckDB + SQL features
python -m claims_intel.models.train       # baseline + LightGBM + SHAP -> artifacts/
python -m claims_intel.rag.download       # CMS manual PDFs
python -m claims_intel.rag.build          # chunks + FAISS index
python -m claims_intel.rag.evaluate       # retrieval metrics
pytest

uvicorn claims_intel.api.main:app --port 8000
cd frontend && npm install && npm run dev  # http://localhost:3000
```

API docs: http://localhost:8000/docs. Main endpoints: `POST /v1/claims/score`, `POST /v1/assistant/ask`, `GET /v1/analytics/overview`, `GET /v1/model/metrics`.

**Optional fine-tuning (GPU, not required to run the app).** Run `python -m claims_intel.finetune.bundle`, upload `artifacts/colab_bundle.zip` and `notebooks/finetune_lora_colab.ipynb` to Google Colab with a T4 GPU, then Run all. Serve the adapter with `RAG_LLM_BACKEND=hf RAG_HF_MODEL=Qwen/Qwen2.5-1.5B-Instruct RAG_LORA_ADAPTER=<path>`.

**Deployment.** The `Dockerfile` rebuilds data, models and the index from source and serves the API. It has no PyTorch: retrieval models run on ONNX Runtime via fastembed. It targets Render's free instance (512 MB, 0.1 CPU), so it sets `RAG_RERANK=0`: retrieval is hybrid without the cross-encoder, and out-of-scope questions are detected from dense similarity instead (90% correct abstention and 5% false refusals on the eval sets, versus 90% and 4% with reranking). Locally, reranking is on by default. The frontend deploys to Vercel with `NEXT_PUBLIC_API_URL` pointing at the API, and `CORS_ORIGINS` on the API set to the frontend URL.

## Project layout

```
src/claims_intel/
  data/        generator (real codes, payer rules, hidden drift), DuckDB pipeline
  sql/         feature SQL
  models/      features, training, evaluation
  api/         FastAPI app, online features, SHAP-to-reason mapping
  rag/         ingestion, hybrid retrieval, generation, retrieval eval
  finetune/    teacher dataset, LoRA training, grounded-answer eval
frontend/      Next.js 16 + Tailwind + Recharts dashboard
notebooks/     optional GPU fine-tuning notebooks (Colab, Kaggle)
tests/         generator, leakage, skew and API tests
```

## Limitations

- **Claims are synthetic.** Real claims are protected health information and no public dataset includes denial outcomes. The generator uses real code sets and documented payer rules with hidden provider-quality factors, so the absolute metrics describe this simulation, not a real payer.
- **The payer policy handbook is fictional.** It is labelled as such in the app; the CMS manuals are real and cited by page.
- **Small evaluation sets.** 48 labeled retrieval questions and 20 out-of-scope questions, and the abstention threshold was chosen on them. A larger held-out set would give tighter estimates.
- Not for clinical or billing decisions.
