from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class ClaimIn(BaseModel):
    """A claim about to be submitted to a payer."""

    claim_id: str | None = None
    patient_id: str
    provider_id: str
    payer_id: str
    service_date: date
    submission_date: date = Field(default_factory=date.today)
    cpt_code: str
    icd10_code: str
    units: int = Field(1, ge=1)
    billed_amount: float = Field(..., gt=0)
    place_of_service: str = "11"
    has_modifier: bool = False
    in_network: bool = True
    referral_on_file: bool = True
    prior_auth_required: bool = False
    prior_auth_obtained: bool = False
    eligibility_verified: bool = True
    missing_fields_count: int = Field(0, ge=0)
    # Needed only for patients not yet in the system.
    age: int | None = Field(None, ge=0, le=120)
    gender: str | None = None


class Reason(BaseModel):
    feature: str
    contribution: float
    message: str
    denial_code: str | None = None
    fix: str | None = None


class AskIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    k: int = Field(5, ge=1, le=10)
    backend: str | None = Field(None, pattern="^(hf|openai|extractive)$")


class Citation(BaseModel):
    n: int
    doc_title: str
    section: str
    section_title: str
    page: int | None
    source: str
    snippet: str
    cited: bool


class AskOut(BaseModel):
    answer: str
    backend: str
    citations: list[Citation]
    retrieval_ms: float
    generation_ms: float


class ScoreOut(BaseModel):
    claim_id: str | None
    denial_probability: float
    risk_level: str
    reasons: list[Reason]
    model_version: str
    latency_ms: float
