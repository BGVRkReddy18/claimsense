"""Real reference codes used by the generator.

Diagnosis codes are ICD-10-CM; procedure codes are CPT/HCPCS. Base prices are
approximate typical billed charges in USD. Denial codes are standard X12 CARC codes.
"""

SPECIALTIES = {
    "cardiology": {
        "procedures": {"93000": 60, "93306": 450, "93458": 3200, "93350": 900},
        "diagnoses": ["I10", "I25.10", "I48.91", "I50.9", "R00.2"],
        "share": 0.15,
    },
    "orthopedics": {
        "procedures": {"29881": 4200, "20610": 180, "73721": 1100, "27447": 9500},
        "diagnoses": ["M17.11", "M23.205", "M25.561", "S83.511A", "M17.0"],
        "share": 0.15,
    },
    "primary_care": {
        "procedures": {"99213": 110, "99214": 165, "99396": 220, "36415": 15},
        "diagnoses": ["Z00.00", "E11.9", "J06.9", "E78.5", "I10"],
        "share": 0.30,
    },
    "radiology": {
        "procedures": {"70450": 600, "71250": 750, "74177": 1300, "72148": 1200},
        "diagnoses": ["R51.9", "R07.9", "R10.9", "R91.8", "M54.50"],
        "share": 0.15,
    },
    "behavioral_health": {
        "procedures": {"90834": 140, "90837": 190, "90791": 230},
        "diagnoses": ["F32.9", "F41.1", "F43.10", "F33.1"],
        "share": 0.10,
    },
    "physical_therapy": {
        "procedures": {"97110": 45, "97140": 42, "97161": 120, "97530": 50},
        "diagnoses": ["M54.50", "M25.511", "S39.012A", "M62.81"],
        "share": 0.15,
    },
}

# Procedures most payers require prior authorization for (advanced imaging, cath, surgery).
PRIOR_AUTH_PROCEDURES = {"93458", "29881", "27447", "73721", "70450", "71250", "74177", "72148"}

# Procedures that commonly carry modifiers (e.g. -59, -25, -LT/RT).
MODIFIER_PRONE = {"20610", "29881", "97140", "97530", "99214", "93000"}

PAYERS = [
    # timely_filing_days: deadline to submit after the service date.
    # strictness: multiplier on medical-necessity review.
    {"payer_id": "PY01", "payer_name": "Medicare", "payer_type": "medicare",
     "timely_filing_days": 365, "strictness": 0.8, "requires_referral": False,
     "network_rate": 0.98, "allowed_ratio": 0.42, "share": 0.30},
    {"payer_id": "PY02", "payer_name": "State Medicaid", "payer_type": "medicaid",
     "timely_filing_days": 180, "strictness": 1.2, "requires_referral": False,
     "network_rate": 0.97, "allowed_ratio": 0.33, "share": 0.20},
    {"payer_id": "PY03", "payer_name": "Commercial PPO", "payer_type": "commercial",
     "timely_filing_days": 90, "strictness": 1.0, "requires_referral": False,
     "network_rate": 0.85, "allowed_ratio": 0.65, "share": 0.32},
    {"payer_id": "PY04", "payer_name": "Commercial HMO", "payer_type": "commercial",
     "timely_filing_days": 90, "strictness": 1.3, "requires_referral": True,
     "network_rate": 0.90, "allowed_ratio": 0.58, "share": 0.18},
]

# Standard Claim Adjustment Reason Codes (CARC) used as denial reasons.
DENIAL_CODES = {
    "CO-18": "Exact duplicate claim/service",
    "CO-27": "Expenses incurred after coverage terminated",
    "CO-29": "The time limit for filing has expired",
    "CO-197": "Precertification/authorization/notification absent",
    "CO-242": "Services not provided by network/primary care providers",
    "CO-288": "Referral absent",
    "CO-11": "The diagnosis is inconsistent with the procedure",
    "CO-16": "Claim/service lacks information or has submission/billing error(s)",
    "CO-4": "The procedure code is inconsistent with the modifier used or a required modifier is missing",
    "CO-50": "Non-covered service because it is not deemed a medical necessity by the payer",
}

# Order in which a payer's adjudication checks fire; the first failing check is the reported reason.
DENIAL_PRIORITY = ["CO-18", "CO-27", "CO-29", "CO-197", "CO-242", "CO-288", "CO-11", "CO-16", "CO-4", "CO-50"]

STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI"]

PLACES_OF_SERVICE = {"11": "office", "22": "outpatient_hospital", "02": "telehealth"}

# Policy change the model never sees in training: from this date the HMO requires
# prior authorization for therapy codes, but provider billing systems are not updated.
POLICY_CHANGE = {
    "date": "2025-10-01",
    "payer_id": "PY04",
    "procedures": {"97110", "97140", "97530"},
}
