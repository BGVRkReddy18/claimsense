# Payer Policy Handbook (fictional payers, demo data)

The payers below are fictional and exist only in this project's synthetic dataset.
Medicare rules elsewhere in the knowledge base come from the real CMS manuals.

## PY01 Medicare: claim submission rules

Timely filing: claims must be filed no later than 12 months (365 days) after the date of service.
Claims received after this limit are denied with CARC CO-29.
Prior authorization: not required for the procedures billed by providers in this network.
Medical necessity: high-cost services may be selected for medical review. Keep clinical documentation
that supports the diagnosis available for every service.
Network: nearly all providers in the dataset participate in Medicare.

## PY02 State Medicaid: claim submission rules

Timely filing: claims must be filed within 180 days of the date of service; late claims are denied with CO-29.
Prior authorization is required for advanced imaging (CPT 70450, 71250, 72148, 73721, 74177), cardiac
catheterization (CPT 93458) and surgical procedures (CPT 29881, 27447). Missing authorization is denied with CO-197.
State Medicaid applies the strictest medical necessity review of all payers in this dataset;
documentation must clearly link the diagnosis to the service. Denials for medical necessity use CO-50.
Always verify eligibility on the date of service; Medicaid coverage changes frequently and services after
coverage ends are denied with CO-27.

## PY03 Commercial PPO: claim submission rules

Timely filing: claims must be filed within 90 days of the date of service. Late claims are denied with CO-29.
Prior authorization is required for advanced imaging, cardiac catheterization and surgery (the same codes as
State Medicaid). Missing authorization is denied with CO-197.
Out-of-network: members may see out-of-network providers, but some out-of-network claims are denied with CO-242
when the plan does not cover the service out of network. Confirm network status before scheduling.
Referrals are not required.

## PY04 Commercial HMO: claim submission rules

Timely filing: claims must be filed within 90 days of the date of service. Late claims are denied with CO-29.
Referral requirement: every visit to a specialist (any specialty other than primary care) requires a referral
from the member's primary care provider on file before the date of service. Claims without a referral are denied
with CO-288.
Network: the HMO does not cover out-of-network services except emergencies. Out-of-network claims are denied
with CO-242.
Prior authorization is required for advanced imaging, cardiac catheterization and surgery. Missing authorization
is denied with CO-197.

## PY04 Commercial HMO: Provider Bulletin 2025-09, therapy prior authorization

Effective for dates of service on or after October 1, 2025, the Commercial HMO requires prior authorization for
outpatient physical therapy services billed with CPT 97110 (therapeutic exercise), 97140 (manual therapy) and
97530 (therapeutic activities). Claims for these services without an approved authorization on file will be
denied with CARC CO-197 (precertification/authorization absent).
Providers should request authorization before the first visit of a plan of care, and update practice
management systems so that these codes are flagged as requiring authorization for this payer. Initial
evaluations (CPT 97161) do not require authorization.

## Denial prevention checklist (all payers)

1. Verify eligibility for the date of service before the visit (prevents CO-27).
2. Check the payer's prior authorization list and obtain authorization before the service (prevents CO-197).
3. For HMO members seeing a specialist, confirm a referral is on file (prevents CO-288).
4. Confirm the provider is in network for the member's plan (prevents CO-242).
5. Make sure the diagnosis code supports the procedure billed (prevents CO-11).
6. Complete every required claim field: patient, provider NPI, dates, codes, units and charges (prevents CO-16).
7. Use modifiers only when valid for the procedure (prevents CO-4).
8. Submit within the payer's filing limit: 365 days for Medicare, 180 for State Medicaid, 90 for commercial plans (prevents CO-29).
9. Do not resubmit a claim that is still pending; send a corrected claim instead (prevents CO-18).
