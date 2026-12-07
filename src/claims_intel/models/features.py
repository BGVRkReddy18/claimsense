"""Feature definitions shared by training and serving."""
from __future__ import annotations

import pandas as pd

CATEGORICAL = ["payer_id", "payer_type", "specialty", "cpt_code", "place_of_service", "gender"]

NUMERIC = [
    "age",
    "units",
    "log_billed_amount",
    "missing_fields_count",
    "days_to_submit",
    "filing_window_used",
    "provider_prior_claims",
    "provider_prior_denial_rate",
    "provider_prior_missing_fields",
    "payer_cpt_prior_claims",
    "payer_cpt_prior_denial_rate",
    "patient_claims_past_year",
    "service_month",
    "submission_dow",
]

BOOLEAN = [
    "has_modifier",
    "in_network",
    "referral_on_file",
    "prior_auth_required",
    "prior_auth_obtained",
    "eligibility_verified",
    "dx_procedure_valid",
    "potential_duplicate",
    "missing_prior_auth",
    "missing_referral",
    "requires_referral",
]

FEATURES = CATEGORICAL + NUMERIC + BOOLEAN
TARGET = "denied"


def fit_categories(df: pd.DataFrame) -> dict[str, list[str]]:
    return {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL}


def prepare(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Select model features with fixed dtypes; unseen categories become missing."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=categories[c])
    for c in BOOLEAN:
        X[c] = X[c].astype(float)
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X
