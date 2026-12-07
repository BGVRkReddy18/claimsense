export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export async function getJSON<T>(path: string): Promise<T> {
  const r = await fetch(`${API_URL}${path}`);
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  return r.json();
}

export async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) {
    const detail = await r.json().catch(() => ({}));
    throw new Error(typeof detail.detail === "string" ? detail.detail : `${r.status} ${r.statusText}`);
  }
  return r.json();
}

export type Claim = {
  claim_id: string;
  patient_id: string;
  provider_id: string;
  payer_id: string;
  service_date: string;
  submission_date: string;
  cpt_code: string;
  icd10_code: string;
  units: number;
  billed_amount: number;
  place_of_service: string;
  has_modifier: boolean;
  in_network: boolean;
  referral_on_file: boolean;
  prior_auth_required: boolean;
  prior_auth_obtained: boolean;
  eligibility_verified: boolean;
  missing_fields_count: number;
};

export type SampleClaim = Claim & { status: "paid" | "denied"; denial_reason_code: string | null };

export type Reason = {
  feature: string;
  contribution: number;
  message: string;
  denial_code: string | null;
  fix: string | null;
};

export type Score = {
  claim_id: string | null;
  denial_probability: number;
  risk_level: "low" | "medium" | "high";
  reasons: Reason[];
  model_version: string;
  latency_ms: number;
};

export type Overview = {
  kpis: { claims: number; denial_rate: number; denied_dollars: number; billed_dollars: number };
  by_month: { month: string; claims: number; denial_rate: number }[];
  by_payer: { payer_name: string; claims: number; denial_rate: number }[];
  by_reason: { code: string; claims: number; dollars: number; description: string }[];
  by_specialty: { specialty: string; claims: number; denial_rate: number }[];
};

export type ModelMetrics = {
  n: number;
  denial_rate: number;
  roc_auc: number;
  pr_auc: number;
  brier: number;
  precision_at_10pct: number;
  recall_at_10pct: number;
  denied_dollars_caught_at_10pct: number;
};

export type MetricsReport = {
  split: { train_end: string; valid_end: string; n_train: number; n_valid: number; n_test: number };
  baseline_logreg: ModelMetrics;
  lightgbm: ModelMetrics;
  lightgbm_best_iteration: number;
  lightgbm_single_claim_latency_ms: number;
  lightgbm_monthly_test_auc: { month: string; n: number; denial_rate: number; roc_auc: number }[];
};

export type RetrievalMode = {
  "hit@1": number;
  "hit@3": number;
  "hit@5": number;
  "mrr@10": number;
  median_latency_ms: number;
};

export type GenerationEval = {
  label: string;
  backend: string;
  base: string;
  adapter: string | null;
  retrieval_mode?: string;
  citation_rate: number;
  cites_relevant: number;
  citation_precision: number;
  invalid_citation_rate: number;
  false_refusal_rate: number;
  correct_abstention_rate: number;
  seconds_per_question: number;
};

export type Evals = {
  retrieval: { n_questions: number; modes: Record<string, RetrievalMode> } | null;
  generation: GenerationEval[];
};

export type Citation = {
  n: number;
  doc_title: string;
  section: string;
  section_title: string;
  page: number | null;
  source: string;
  snippet: string;
  cited: boolean;
};

export type AskResponse = {
  answer: string;
  backend: string;
  citations: Citation[];
  retrieval_ms: number;
  generation_ms: number;
};

export function toClaim(s: SampleClaim): Claim {
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  const { status, denial_reason_code, ...claim } = s;
  return claim;
}
