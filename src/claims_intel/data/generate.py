"""Synthetic healthcare claims generator.

Real claims are protected health information, and no public dataset carries
payer denial outcomes. We simulate them with real codes and documented payer
rules. Each provider has a hidden billing quality and each claim has hidden
factors (lapsed coverage, true policy requirements), so outcomes are learnable
but not trivially so, as in real data.

Output tables (CSV in data/raw): payers, providers, patients, claims, remits, code_crosswalk.
Columns prefixed with "_" are hidden ground truth and are not written to disk.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from claims_intel.config import RAW_DIR
from claims_intel.data.reference import (
    DENIAL_PRIORITY,
    MODIFIER_PRONE,
    PAYERS,
    PLACES_OF_SERVICE,
    POLICY_CHANGE,
    PRIOR_AUTH_PROCEDURES,
    SPECIALTIES,
    STATES,
)


def make_payers() -> pd.DataFrame:
    return pd.DataFrame(PAYERS)


def make_providers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    names = list(SPECIALTIES)
    shares = np.array([SPECIALTIES[s]["share"] for s in names])
    return pd.DataFrame({
        "provider_id": [f"PR{i:04d}" for i in range(n)],
        "specialty": rng.choice(names, n, p=shares / shares.sum()),
        "state": rng.choice(STATES, n),
        # Most practices bill cleanly; a long tail does not.
        "_billing_quality": rng.beta(5, 2, n),
        "_volume": rng.lognormal(0, 0.8, n),
    })


def make_patients(rng: np.random.Generator, n: int, payers: pd.DataFrame) -> pd.DataFrame:
    shares = payers["share"].to_numpy()
    payer_id = rng.choice(payers["payer_id"], n, p=shares / shares.sum())
    is_medicare = payer_id == "PY01"
    # Medicare is mostly 65+, with a small disability-eligible group under 65.
    medicare_age = np.where(rng.random(n) < 0.05, rng.integers(25, 65, n), rng.integers(65, 96, n))
    other_age = rng.integers(0, 65, n)
    return pd.DataFrame({
        "patient_id": [f"PT{i:06d}" for i in range(n)],
        "age": np.where(is_medicare, medicare_age, other_age),
        "gender": rng.choice(["F", "M"], n),
        "state": rng.choice(STATES, n),
        "payer_id": payer_id,
    })


def make_claims(
    rng: np.random.Generator,
    n: int,
    providers: pd.DataFrame,
    patients: pd.DataFrame,
    payers: pd.DataFrame,
    start: str,
    end: str,
) -> pd.DataFrame:
    vol = providers["_volume"].to_numpy()
    prov = providers.iloc[rng.choice(len(providers), n, p=vol / vol.sum())].reset_index(drop=True)
    pat = patients.iloc[rng.integers(0, len(patients), n)].reset_index(drop=True)
    pay = payers.set_index("payer_id").loc[pat["payer_id"]].reset_index()
    q = prov["_billing_quality"].to_numpy()
    specialty = prov["specialty"].to_numpy()

    # Procedure, base price and diagnosis per specialty.
    cpt = np.empty(n, dtype=object)
    base_price = np.zeros(n)
    icd = np.empty(n, dtype=object)
    for spec, ref in SPECIALTIES.items():
        mask = specialty == spec
        k = int(mask.sum())
        codes = list(ref["procedures"])
        chosen = rng.choice(codes, k)
        cpt[mask] = chosen
        base_price[mask] = [ref["procedures"][c] for c in chosen]
        icd[mask] = rng.choice(ref["diagnoses"], k)

    # Coding errors: a diagnosis from an unrelated specialty.
    all_dx = sorted({d for ref in SPECIALTIES.values() for d in ref["diagnoses"]})
    miscoded = rng.random(n) < 0.01 + 0.06 * (1 - q)
    for i in np.flatnonzero(miscoded):
        valid = SPECIALTIES[specialty[i]]["diagnoses"]
        icd[i] = rng.choice([d for d in all_dx if d not in valid])

    units = np.where(specialty == "physical_therapy", rng.integers(1, 5, n), 1)
    billed = np.round(base_price * units * rng.lognormal(0, 0.2, n), 2)

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    span = (end_ts - start_ts).days
    service_date = start_ts + pd.to_timedelta(rng.integers(0, span, n), unit="D")
    # Submission delay: clean billers submit within days, poor ones take weeks; a few get lost.
    delay = rng.exponential(4 + 30 * (1 - q) ** 2)
    lost = rng.random(n) < 0.01 + 0.03 * (1 - q)
    delay = np.where(lost, delay + rng.uniform(60, 400, n), delay)
    days_to_submit = np.round(delay).astype(int)
    submission_date = service_date + pd.to_timedelta(days_to_submit, unit="D")

    pos = np.full(n, "11", dtype=object)
    pos[np.isin(cpt, list(PRIOR_AUTH_PROCEDURES))] = "22"
    tele = (specialty == "behavioral_health") & (rng.random(n) < 0.4)
    pos[tele] = "02"

    is_hmo = pay["requires_referral"].to_numpy()
    in_network = rng.random(n) < pay["network_rate"].to_numpy()
    specialist = specialty != "primary_care"
    referral_needed = is_hmo & specialist
    referral_on_file = np.where(referral_needed, rng.random(n) < 0.70 + 0.25 * q, True)

    # Prior auth as the provider's billing system knows it (not updated for the policy change).
    pa_required = np.isin(cpt, list(PRIOR_AUTH_PROCEDURES)) & (pay["payer_id"].to_numpy() != "PY01")
    pa_obtained = np.where(pa_required, rng.random(n) < 0.70 + 0.28 * q, False)

    has_modifier = np.isin(cpt, list(MODIFIER_PRONE)) & (rng.random(n) < 0.5)
    eligibility_verified = rng.random(n) < 0.65 + 0.30 * q
    missing_fields = rng.poisson(0.02 + 0.35 * (1 - q) ** 2)

    return pd.DataFrame({
        "claim_id": [f"CL{i:07d}" for i in range(n)],
        "patient_id": pat["patient_id"],
        "provider_id": prov["provider_id"],
        "payer_id": pat["payer_id"],
        "service_date": service_date.date,
        "submission_date": submission_date.date,
        "cpt_code": cpt,
        "icd10_code": icd,
        "units": units,
        "billed_amount": billed,
        "place_of_service": pos,
        "has_modifier": has_modifier,
        "in_network": in_network,
        "referral_on_file": referral_on_file,
        "prior_auth_required": pa_required,
        "prior_auth_obtained": pa_obtained,
        "eligibility_verified": eligibility_verified,
        "missing_fields_count": missing_fields,
        "_billing_quality": q,
        "_is_duplicate": False,
        "_coverage_lapsed": rng.random(n) < np.where(eligibility_verified, 0.004, 0.05),
        "_modifier_error": has_modifier & (rng.random(n) < 0.05 + 0.25 * (1 - q)),
    })


def add_duplicates(rng: np.random.Generator, claims: pd.DataFrame, rate: float = 0.015) -> pd.DataFrame:
    """Resubmit some claims unchanged a few days later, which payers deny as duplicates."""
    w = 1 - claims["_billing_quality"].to_numpy()
    k = int(len(claims) * rate)
    dup = claims.iloc[rng.choice(len(claims), k, replace=False, p=w / w.sum())].copy()
    dup["submission_date"] = (
        pd.to_datetime(dup["submission_date"]) + pd.to_timedelta(rng.integers(3, 21, k), unit="D")
    ).dt.date
    dup["_is_duplicate"] = True
    start = len(claims)
    dup["claim_id"] = [f"CL{i:07d}" for i in range(start, start + k)]
    return pd.concat([claims, dup], ignore_index=True)


def adjudicate(rng: np.random.Generator, claims: pd.DataFrame, patients: pd.DataFrame,
               payers: pd.DataFrame) -> pd.DataFrame:
    """Apply payer rules; each rule fires with a probability, the first firing rule is the denial reason."""
    n = len(claims)
    pay = payers.set_index("payer_id").loc[claims["payer_id"]].reset_index()
    age = patients.set_index("patient_id").loc[claims["patient_id"], "age"].to_numpy()
    q = claims["_billing_quality"].to_numpy()
    service = pd.to_datetime(claims["service_date"])
    submit = pd.to_datetime(claims["submission_date"])
    days_late = (submit - service).dt.days.to_numpy()
    cpt = claims["cpt_code"].to_numpy()
    billed = claims["billed_amount"].to_numpy()

    valid_dx = {(c, d) for ref in SPECIALTIES.values() for c in ref["procedures"] for d in ref["diagnoses"]}
    dx_ok = np.array([(c, d) in valid_dx for c, d in zip(cpt, claims["icd10_code"])])

    # The payer's true prior-auth rule includes the policy change the providers don't know about.
    policy = (
        (claims["payer_id"].to_numpy() == POLICY_CHANGE["payer_id"])
        & np.isin(cpt, list(POLICY_CHANGE["procedures"]))
        & (service >= pd.Timestamp(POLICY_CHANGE["date"])).to_numpy()
    )
    true_pa_required = claims["prior_auth_required"].to_numpy() | policy
    pa_obtained = claims["prior_auth_obtained"].to_numpy() | (policy & (rng.random(n) < 0.1))

    strict = pay["strictness"].to_numpy()
    p = {
        "CO-18": np.where(claims["_is_duplicate"], 0.97, 0.0),
        "CO-27": np.where(claims["_coverage_lapsed"], 0.95, 0.0),
        "CO-29": np.where(days_late > pay["timely_filing_days"].to_numpy(), 0.98, 0.0),
        "CO-197": np.where(true_pa_required & ~pa_obtained, 0.90, 0.0),
        "CO-242": np.where(~claims["in_network"].to_numpy(),
                           np.where(pay["requires_referral"], 0.85, 0.15), 0.0),
        "CO-288": np.where(~claims["referral_on_file"].to_numpy(), 0.70, 0.0),
        "CO-11": np.where(~dx_ok, 0.80, 0.0),
        "CO-16": 1 - (0.65 ** claims["missing_fields_count"].to_numpy()) * 0.992,
        "CO-4": np.where(claims["_modifier_error"], 0.75, 0.0),
        "CO-50": strict * (0.005 + 0.03 * (billed > 1000) + 0.02 * (age >= 80) + 0.02 * (1 - q)),
    }

    reason = np.full(n, None, dtype=object)
    for code in reversed(DENIAL_PRIORITY):  # higher-priority codes overwrite lower ones
        fired = rng.random(n) < p[code]
        reason[fired] = code

    denied = reason != None  # noqa: E711 (elementwise comparison on object array)
    allowed = billed * pay["allowed_ratio"].to_numpy() * rng.uniform(0.9, 1.05, n)
    return pd.DataFrame({
        "claim_id": claims["claim_id"],
        "status": np.where(denied, "denied", "paid"),
        "denial_reason_code": reason,
        "paid_amount": np.where(denied, 0.0, np.round(allowed, 2)),
        "adjudication_date": (submit + pd.to_timedelta(rng.integers(7, 31, n), unit="D")).dt.date,
    })


def make_crosswalk() -> pd.DataFrame:
    """Valid procedure-diagnosis pairs, the kind of edit table claim scrubbers use."""
    rows = [(c, d) for ref in SPECIALTIES.values() for c in ref["procedures"] for d in ref["diagnoses"]]
    return pd.DataFrame(sorted(set(rows)), columns=["cpt_code", "icd10_code"])


def generate(n_claims: int = 100_000, n_patients: int = 20_000, n_providers: int = 400,
             seed: int = 42, start: str = "2024-01-01", end: str = "2025-12-31") -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    payers = make_payers()
    providers = make_providers(rng, n_providers)
    patients = make_patients(rng, n_patients, payers)
    claims = make_claims(rng, n_claims, providers, patients, payers, start, end)
    claims = add_duplicates(rng, claims)
    remits = adjudicate(rng, claims, patients, payers)
    return {
        "payers": payers.drop(columns=["share"]),
        "providers": providers,
        "patients": patients,
        "claims": claims,
        "remits": remits,
        "code_crosswalk": make_crosswalk(),
    }


def write(tables: dict[str, pd.DataFrame], out_dir: Path = RAW_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        public = df[[c for c in df.columns if not c.startswith("_")]]
        public.to_csv(out_dir / f"{name}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--claims", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    args = ap.parse_args()
    tables = generate(n_claims=args.claims, seed=args.seed)
    write(tables, args.out)
    remits = tables["remits"]
    print(f"wrote {len(tables['claims']):,} claims to {args.out}")
    print(f"denial rate: {(remits['status'] == 'denied').mean():.1%}")
    print(remits["denial_reason_code"].value_counts().to_string())


if __name__ == "__main__":
    main()
