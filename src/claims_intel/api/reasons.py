"""Turn per-claim SHAP contributions into messages a billing specialist can act on."""
from __future__ import annotations

from claims_intel.data.reference import DENIAL_CODES

FIXES = {
    "CO-16": "Complete all required claim fields before submitting.",
    "CO-242": "Confirm the provider's network status or obtain an out-of-network exception.",
    "CO-11": "Review coding: the diagnosis must support medical necessity for the procedure.",
    "CO-4": "Check that the modifier is valid for this procedure and payer.",
    "CO-197": "Obtain prior authorization from the payer and attach the authorization number.",
    "CO-29": "Submit immediately; if past the deadline, gather proof of timely filing for appeal.",
    "CO-18": "Check whether this service was already billed; void or correct instead of resubmitting.",
    "CO-27": "Run an eligibility check to confirm active coverage on the date of service.",
    "CO-288": "Get a referral from the patient's primary care provider on file.",
    "CO-50": "Attach clinical documentation supporting medical necessity.",
}


def _risk_message(feature: str, row: dict) -> tuple[str, str | None] | None:
    """Message and likely denial code when the feature's value points toward denial, else None."""
    v = row.get(feature)
    if feature == "missing_fields_count" and v and v > 0:
        return f"{int(v)} required field(s) missing or invalid", "CO-16"
    if feature == "in_network" and v == 0:
        return "Provider is out of network for this payer", "CO-242"
    if feature == "dx_procedure_valid" and v == 0:
        return f"Diagnosis {row['icd10_code']} does not support procedure {row['cpt_code']}", "CO-11"
    if feature == "has_modifier" and v == 1:
        return "Modifier present; modifiers on this procedure are often rejected", "CO-4"
    if feature in ("missing_prior_auth", "prior_auth_obtained", "prior_auth_required") and row.get("missing_prior_auth") == 1:
        return "Prior authorization required but not obtained", "CO-197"
    if feature in ("filing_window_used", "days_to_submit") and row.get("filing_window_used", 0) > 0.5:
        return (f"Submitted {int(row['days_to_submit'])} days after service; "
                f"payer limit is {int(row['timely_filing_days'])} days"), "CO-29"
    if feature == "potential_duplicate" and v == 1:
        return "Same patient, provider, procedure and date was already submitted", "CO-18"
    if feature == "eligibility_verified" and v == 0:
        return "Patient eligibility was not verified", "CO-27"
    if feature in ("referral_on_file", "missing_referral", "requires_referral") and row.get("missing_referral") == 1:
        return "Payer requires a referral for this specialist and none is on file", "CO-288"
    if feature == "provider_prior_denial_rate" and v is not None:
        return f"This provider's historical denial rate is {v:.0%}", None
    if feature == "payer_cpt_prior_denial_rate" and v is not None:
        return f"This payer has denied procedure {row['cpt_code']} {v:.0%} of the time", None
    if feature == "log_billed_amount":
        return "High billed amount draws medical-necessity review", "CO-50"
    if feature == "age" and v is not None and v >= 80:
        return "Patient age draws medical-necessity review", "CO-50"
    return None


def explain(contributions: dict[str, float], row: dict, top_k: int = 4, min_contribution: float = 0.05) -> list[dict]:
    """contributions: feature -> SHAP value in log-odds (positive raises denial risk)."""
    reasons, seen_codes = [], set()
    for feature, c in sorted(contributions.items(), key=lambda kv: -kv[1]):
        if c < min_contribution or len(reasons) == top_k:
            break
        found = _risk_message(feature, row)
        if not found:
            continue
        message, code = found
        if code and code in seen_codes:
            continue
        if code:
            seen_codes.add(code)
        reasons.append({
            "feature": feature,
            "contribution": round(float(c), 3),
            "message": message,
            "denial_code": code,
            "fix": FIXES.get(code) if code else None,
        })
    return reasons


def code_description(code: str) -> str:
    return DENIAL_CODES.get(code, "")
