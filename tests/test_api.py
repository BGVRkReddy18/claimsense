"""API tests against the built database and trained model (run the pipeline and training first)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from claims_intel.config import ARTIFACTS_DIR, DB_PATH

pytestmark = pytest.mark.skipif(
    not (DB_PATH.exists() and (ARTIFACTS_DIR / "denial_model.joblib").exists()),
    reason="needs data/claims.duckdb and artifacts/denial_model.joblib",
)


@pytest.fixture(scope="module")
def client():
    from claims_intel.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def stored():
    from claims_intel.data.pipeline import load_features

    return load_features().sample(300, random_state=1)


def test_online_features_match_sql_pipeline(client, stored):
    """Training/serving skew check: online features must equal the batch SQL features."""
    from claims_intel.api.main import CLAIM_FIELDS, state
    from claims_intel.models.features import FEATURES

    scorer = state["scorer"]
    for _, row in stored.iterrows():
        claim = {k: row[k] for k in CLAIM_FIELDS if k in row}
        claim.update(age=None, gender=None,
                     service_date=row["service_date"].date() if hasattr(row["service_date"], "date") else row["service_date"],
                     submission_date=row["submission_date"].date() if hasattr(row["submission_date"], "date") else row["submission_date"])
        online = scorer.features(claim)
        for f in FEATURES:
            a, b = online[f], row[f]
            if pd.isna(a) and pd.isna(b):
                continue
            if isinstance(b, float) or isinstance(a, float):
                assert float(a) == pytest.approx(float(b), rel=1e-9), (row["claim_id"], f, a, b)
            else:
                assert a == b, (row["claim_id"], f, a, b)


def test_score_risky_claim_explains_why(client):
    claim = client.get("/v1/claims/samples", params={"n": 1}).json()[0]
    claim.pop("status"), claim.pop("denial_reason_code")
    claim.update(in_network=False, missing_fields_count=3, prior_auth_required=True, prior_auth_obtained=False)
    r = client.post("/v1/claims/score", json=claim)
    assert r.status_code == 200
    body = r.json()
    assert body["risk_level"] == "high"
    codes = {x["denial_code"] for x in body["reasons"]}
    assert {"CO-16", "CO-197"} & codes


def test_unknown_payer_is_rejected(client):
    claim = client.get("/v1/claims/samples", params={"n": 1}).json()[0]
    claim.pop("status"), claim.pop("denial_reason_code")
    claim["payer_id"] = "NOPE"
    assert client.post("/v1/claims/score", json=claim).status_code == 422


def test_assistant_answers_with_citations(client):
    from claims_intel.api.main import state

    if "retriever" not in state:
        pytest.skip("knowledge base not built")
    r = client.post("/v1/assistant/ask", json={"question": "What does denial code CO-197 mean?", "backend": "extractive"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"][0]["section"] == "CO-197"
    assert any(c["cited"] for c in body["citations"])


def test_dashboard_endpoints(client):
    assert client.get("/health").json()["status"] == "ok"
    ov = client.get("/v1/analytics/overview").json()
    assert 0.1 < ov["kpis"]["denial_rate"] < 0.25
    assert client.get("/v1/model/metrics").json()["lightgbm"]["roc_auc"] > 0.85
