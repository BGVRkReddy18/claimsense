"""Online feature computation and scoring for a single claim.

Features must match src/claims_intel/sql/features.sql exactly; tests/test_api.py checks
that scoring an existing claim here reproduces its row in claim_features.
"""
from __future__ import annotations

import math
import threading
import time
from datetime import date, timedelta
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd

from claims_intel.api.reasons import explain
from claims_intel.config import ADJUDICATION_LAG_DAYS, ARTIFACTS_DIR, DB_PATH
from claims_intel.models.features import FEATURES, prepare

HISTORY_SQL = """
SELECT
    (SELECT COUNT(*) FROM claim_features WHERE provider_id = $provider AND submission_date <= $known_before),
    (SELECT AVG(denied) FROM claim_features WHERE provider_id = $provider AND submission_date <= $known_before),
    (SELECT AVG(missing_fields_count) FROM claim_features WHERE provider_id = $provider AND submission_date <= $known_before),
    (SELECT COUNT(*) FROM claim_features WHERE payer_id = $payer AND cpt_code = $cpt AND submission_date <= $known_before),
    (SELECT AVG(denied) FROM claim_features WHERE payer_id = $payer AND cpt_code = $cpt AND submission_date <= $known_before),
    (SELECT COUNT(*) FROM claim_features WHERE patient_id = $patient
        AND submission_date BETWEEN $year_ago AND $day_before),
    (SELECT COUNT(*) > 0 FROM claim_features WHERE patient_id = $patient AND provider_id = $provider
        AND cpt_code = $cpt AND service_date = $service
        AND (submission_date < $submitted OR (submission_date = $submitted AND claim_id < $claim_id)))
"""

HISTORY_COLUMNS = [
    "provider_prior_claims", "provider_prior_denial_rate", "provider_prior_missing_fields",
    "payer_cpt_prior_claims", "payer_cpt_prior_denial_rate", "patient_claims_past_year",
    "potential_duplicate",
]


def risk_level(p: float) -> str:
    return "high" if p >= 0.5 else "medium" if p >= 0.2 else "low"


class ClaimScorer:
    def __init__(self, model_path: Path = ARTIFACTS_DIR / "denial_model.joblib", db_path: Path = DB_PATH):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.categories = bundle["categories"]
        self.model_version = f"lgbm-{int(model_path.stat().st_mtime)}"
        self._con = duckdb.connect(str(db_path), read_only=True)
        self._lock = threading.Lock()
        q = self._con.execute
        self.payers = q("SELECT * FROM payers").df().set_index("payer_id").to_dict("index")
        self.providers = q("SELECT * FROM providers").df().set_index("provider_id").to_dict("index")
        self.patients = q("SELECT * FROM patients").df().set_index("patient_id").to_dict("index")
        self.crosswalk = set(map(tuple, q("SELECT cpt_code, icd10_code FROM code_crosswalk").fetchall()))

    def cursor(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            return self._con.cursor()

    def features(self, claim: dict) -> dict:
        payer = self.payers.get(claim["payer_id"])
        provider = self.providers.get(claim["provider_id"])
        if payer is None:
            raise KeyError(f"unknown payer_id {claim['payer_id']}")
        if provider is None:
            raise KeyError(f"unknown provider_id {claim['provider_id']}")
        patient = self.patients.get(claim["patient_id"], {})
        age = claim.get("age") if claim.get("age") is not None else patient.get("age")
        gender = claim.get("gender") or patient.get("gender")

        service: date = claim["service_date"]
        submitted: date = claim["submission_date"]
        history = self.cursor().execute(HISTORY_SQL, {
            "provider": claim["provider_id"],
            "payer": claim["payer_id"],
            "cpt": claim["cpt_code"],
            "patient": claim["patient_id"],
            "service": service,
            "submitted": submitted,
            "claim_id": claim.get("claim_id") or "￿",  # new claims sort after every stored id
            "known_before": submitted - timedelta(days=ADJUDICATION_LAG_DAYS + 1),
            "year_ago": submitted - timedelta(days=365),
            "day_before": submitted - timedelta(days=1),
        }).fetchone()

        days = (submitted - service).days
        specialty = provider["specialty"]
        missing_referral = bool(payer["requires_referral"] and specialty != "primary_care" and not claim["referral_on_file"])
        return {
            **claim,
            **dict(zip(HISTORY_COLUMNS, history)),
            "age": age,
            "gender": gender,
            "payer_type": payer["payer_type"],
            "timely_filing_days": payer["timely_filing_days"],
            "requires_referral": payer["requires_referral"],
            "specialty": specialty,
            "dx_procedure_valid": (claim["cpt_code"], claim["icd10_code"]) in self.crosswalk,
            "days_to_submit": days,
            "filing_window_used": days / payer["timely_filing_days"],
            "missing_prior_auth": claim["prior_auth_required"] and not claim["prior_auth_obtained"],
            "missing_referral": missing_referral,
            "log_billed_amount": math.log1p(claim["billed_amount"]),
            "service_month": service.month,
            "submission_dow": (submitted.isoweekday() % 7),  # DuckDB dayofweek: Sunday = 0
        }

    def score(self, claim: dict) -> dict:
        t0 = time.perf_counter()
        row = self.features(claim)
        X = prepare(pd.DataFrame([row]), self.categories)
        p = float(self.model.predict_proba(X)[0, 1])
        contrib = self.model.predict(X, pred_contrib=True)[0][:-1]  # last column is the bias term
        values = {f: _plain(v) for f, v in X.iloc[0].items()}
        reasons = explain(dict(zip(FEATURES, contrib)), {**row, **values})
        return {
            "claim_id": claim.get("claim_id"),
            "denial_probability": round(p, 4),
            "risk_level": risk_level(p),
            "reasons": reasons,
            "model_version": self.model_version,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


def _plain(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    return v
