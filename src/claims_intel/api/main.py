"""FastAPI service: claim scoring, model metrics and dashboard analytics."""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from claims_intel.api.reasons import code_description
from claims_intel.api.schemas import AskIn, AskOut, ClaimIn, ScoreOut
from claims_intel.api.scoring import ClaimScorer
from claims_intel.config import ARTIFACTS_DIR, VALID_END

CLAIM_FIELDS = list(ClaimIn.model_fields)
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["scorer"] = ClaimScorer()
    if os.environ.get("RAG_ENABLED", "1") == "1":
        try:
            from claims_intel.rag.retrieve import Retriever

            state["retriever"] = Retriever()
        except (FileNotFoundError, RuntimeError) as e:  # knowledge base not built yet
            print(f"assistant disabled: {e}")
    yield
    state.clear()


app = FastAPI(title="Claims Intelligence API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def scorer() -> ClaimScorer:
    return state["scorer"]


def rows(sql: str, params: list | None = None) -> list[dict]:
    return scorer().cursor().execute(sql, params or []).df().to_dict("records")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_version": scorer().model_version}


@app.post("/v1/claims/score", response_model=ScoreOut)
def score(claim: ClaimIn) -> dict:
    try:
        return scorer().score(claim.model_dump())
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e.args[0])) from e


@app.post("/v1/claims/score-batch", response_model=list[ScoreOut])
def score_batch(claims: list[ClaimIn]) -> list[dict]:
    if len(claims) > 500:
        raise HTTPException(status_code=413, detail="at most 500 claims per batch")
    try:
        return [scorer().score(c.model_dump()) for c in claims]
    except KeyError as e:
        raise HTTPException(status_code=422, detail=str(e.args[0])) from e


@app.post("/v1/assistant/ask", response_model=AskOut)
def ask(req: AskIn) -> dict:
    from claims_intel.rag.generate import answer

    retriever = state.get("retriever")
    if retriever is None:
        raise HTTPException(status_code=503, detail="knowledge base not built; run python -m claims_intel.rag.build")
    passages = retriever.search(req.question, k=req.k)
    result = answer(req.question, passages, backend=req.backend)
    return {
        **result,
        "retrieval_ms": passages[0]["latency_ms"] if passages else 0.0,
        "citations": [
            {"n": i, "doc_title": p["doc_title"], "section": p["section"], "section_title": p["section_title"],
             "page": p["page"], "source": p["source"], "snippet": " ".join(p["text"].split()[:60]) + " ...",
             "cited": i in result["cited"]}
            for i, p in enumerate(passages, 1)
        ],
    }


@app.get("/v1/claims/samples")
def samples(n: int = Query(20, ge=1, le=200), risky_only: bool = False, seed: int = 0) -> list[dict]:
    """Held-out test claims with their real outcome, for demos. risky_only mixes in more denials."""
    where = "AND (denied = 1 OR hash(claim_id || 'mix' || ?) % 4 = 0)" if risky_only else ""
    cols = ", ".join(
        f"CAST({c} AS VARCHAR) AS {c}" if c.endswith("_date") else c for c in CLAIM_FIELDS[:-2]
    )
    return rows(
        f"""SELECT {cols}, status, denial_reason_code FROM claim_features
            WHERE submission_date >= ? {where} ORDER BY hash(claim_id || ?) LIMIT ?""",
        [VALID_END, *([str(seed)] if risky_only else []), str(seed), n],
    )


@app.get("/v1/model/metrics")
def model_metrics() -> dict:
    return json.loads((ARTIFACTS_DIR / "metrics.json").read_text())


@app.get("/v1/model/evals")
def evals() -> dict:
    """Retrieval and LLM evaluation results, whichever have been produced."""
    rag_path = ARTIFACTS_DIR / "rag_eval.json"
    rag = json.loads(rag_path.read_text()) if rag_path.exists() else None
    llm = [json.loads(p.read_text())["metrics"] for p in sorted(ARTIFACTS_DIR.glob("llm_eval_*.json"))
           if not p.stem.endswith("smoke")]
    return {"retrieval": rag, "generation": llm}


@app.get("/v1/model/feature-importance")
def feature_importance() -> list[dict]:
    import pandas as pd

    return pd.read_csv(ARTIFACTS_DIR / "shap_importance.csv").to_dict("records")


@app.get("/v1/analytics/overview")
def overview() -> dict:
    kpis = rows("""
        SELECT COUNT(*) AS claims, AVG(denied) AS denial_rate,
               SUM(billed_amount) FILTER (WHERE denied = 1) AS denied_dollars,
               SUM(billed_amount) AS billed_dollars
        FROM claim_features""")[0]
    by_month = rows("""
        SELECT strftime(date_trunc('month', service_date), '%Y-%m') AS month,
               COUNT(*) AS claims, AVG(denied) AS denial_rate
        FROM claim_features WHERE service_date < DATE '2026-01-01'
        GROUP BY 1 ORDER BY 1""")
    by_payer = rows("""
        SELECT p.payer_name, COUNT(*) AS claims, AVG(f.denied) AS denial_rate
        FROM claim_features f JOIN payers p USING (payer_id) GROUP BY 1 ORDER BY 3 DESC""")
    by_reason = rows("""
        SELECT denial_reason_code AS code, COUNT(*) AS claims, SUM(billed_amount) AS dollars
        FROM claim_features WHERE denied = 1 GROUP BY 1 ORDER BY 2 DESC""")
    for r in by_reason:
        r["description"] = code_description(r["code"])
    by_specialty = rows("""
        SELECT specialty, COUNT(*) AS claims, AVG(denied) AS denial_rate
        FROM claim_features GROUP BY 1 ORDER BY 3 DESC""")
    return {"kpis": kpis, "by_month": by_month, "by_payer": by_payer,
            "by_reason": by_reason, "by_specialty": by_specialty}


@app.get("/v1/reference")
def reference() -> dict:
    """Values for the claim form's dropdowns."""
    s = scorer()
    return {
        "payers": [{"payer_id": k, **v} for k, v in s.payers.items()],
        "providers": [{"provider_id": k, **v} for k, v in list(s.providers.items())],
        "procedure_diagnosis_pairs": sorted(s.crosswalk),
    }
