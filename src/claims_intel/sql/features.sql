-- Claim-level features for denial prediction.
-- Leakage rule: a claim may only use outcomes of claims adjudicated before it was submitted.
-- Adjudication takes at most 30 days, so history windows end 31 days before submission.

CREATE OR REPLACE TABLE claim_features AS
WITH base AS (
    SELECT
        c.claim_id,
        c.patient_id,
        c.provider_id,
        c.payer_id,
        c.service_date,
        c.submission_date,
        c.cpt_code,
        c.icd10_code,
        c.units,
        c.billed_amount,
        c.place_of_service,
        c.has_modifier,
        c.in_network,
        c.referral_on_file,
        c.prior_auth_required,
        c.prior_auth_obtained,
        c.eligibility_verified,
        c.missing_fields_count,
        p.payer_type,
        p.timely_filing_days,
        p.requires_referral,
        pr.specialty,
        pa.age,
        pa.gender,
        r.status,
        r.denial_reason_code,
        CASE WHEN r.status = 'denied' THEN 1 ELSE 0 END AS denied,
        (cw.cpt_code IS NOT NULL) AS dx_procedure_valid
    FROM claims c
    JOIN payers p ON p.payer_id = c.payer_id
    JOIN providers pr ON pr.provider_id = c.provider_id
    JOIN patients pa ON pa.patient_id = c.patient_id
    JOIN remits r ON r.claim_id = c.claim_id
    LEFT JOIN code_crosswalk cw ON cw.cpt_code = c.cpt_code AND cw.icd10_code = c.icd10_code
),
hist AS (
    SELECT
        *,
        COUNT(*) OVER provider_hist AS provider_prior_claims,
        AVG(denied) OVER provider_hist AS provider_prior_denial_rate,
        AVG(missing_fields_count) OVER provider_hist AS provider_prior_missing_fields,
        COUNT(*) OVER payer_cpt_hist AS payer_cpt_prior_claims,
        AVG(denied) OVER payer_cpt_hist AS payer_cpt_prior_denial_rate,
        COUNT(*) OVER patient_year AS patient_claims_past_year,
        -- Same patient, provider, procedure and service date already submitted: likely duplicate.
        COUNT(*) OVER same_service > 0 AS potential_duplicate
    FROM base
    WINDOW
        provider_hist AS (
            PARTITION BY provider_id ORDER BY submission_date
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 31 DAYS PRECEDING),
        payer_cpt_hist AS (
            PARTITION BY payer_id, cpt_code ORDER BY submission_date
            RANGE BETWEEN UNBOUNDED PRECEDING AND INTERVAL 31 DAYS PRECEDING),
        patient_year AS (
            PARTITION BY patient_id ORDER BY submission_date
            RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAYS PRECEDING),
        same_service AS (
            PARTITION BY patient_id, provider_id, cpt_code, service_date
            ORDER BY submission_date, claim_id
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
)
SELECT
    *,
    date_diff('day', service_date, submission_date) AS days_to_submit,
    date_diff('day', service_date, submission_date) / timely_filing_days AS filing_window_used,
    prior_auth_required AND NOT prior_auth_obtained AS missing_prior_auth,
    requires_referral AND specialty <> 'primary_care' AND NOT referral_on_file AS missing_referral,
    ln(1 + billed_amount) AS log_billed_amount,
    month(service_date) AS service_month,
    dayofweek(submission_date) AS submission_dow
FROM hist
ORDER BY submission_date, claim_id;
