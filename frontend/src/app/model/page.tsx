"use client";

import useSWR from "swr";
import { ChartCard, CompareBars, HBar, TrendLine } from "@/components/charts";
import { Card, CardHeader, ErrorState, PageHeader, Skeleton, Stat } from "@/components/ui";
import { getJSON, type Evals, type MetricsReport } from "@/lib/api";
import { cn, monthLabel, num, pct } from "@/lib/format";

const FEATURE_LABELS: Record<string, string> = {
  missing_fields_count: "Missing fields",
  in_network: "In network",
  dx_procedure_valid: "Diagnosis supports procedure",
  has_modifier: "Modifier billed",
  missing_prior_auth: "Missing prior auth",
  filing_window_used: "Filing window used",
  potential_duplicate: "Potential duplicate",
  eligibility_verified: "Eligibility verified",
  referral_on_file: "Referral on file",
  requires_referral: "Payer requires referral",
  provider_prior_denial_rate: "Provider denial history",
  payer_cpt_prior_denial_rate: "Payer × procedure denial history",
  log_billed_amount: "Billed amount",
  age: "Patient age",
  days_to_submit: "Days to submit",
  missing_referral: "Missing referral",
  cpt_code: "Procedure code",
  payer_id: "Payer",
  specialty: "Specialty",
  prior_auth_required: "Prior auth required",
  prior_auth_obtained: "Prior auth obtained",
  provider_prior_missing_fields: "Provider missing-field history",
  patient_claims_past_year: "Patient claims (past year)",
  payer_cpt_prior_claims: "Payer × procedure volume",
  provider_prior_claims: "Provider volume",
};

const MODE_LABELS: Record<string, string> = {
  bm25: "Keyword (BM25)",
  dense: "Vector (bge-small + FAISS)",
  hybrid: "Hybrid (RRF fusion)",
  hybrid_rerank: "Hybrid + cross-encoder rerank",
};

export default function ModelPage() {
  const { data: m, error } = useSWR<MetricsReport>("/v1/model/metrics", getJSON);
  const { data: shap } = useSWR<{ feature: string; mean_abs_shap: number }[]>("/v1/model/feature-importance", getJSON);
  const { data: evals } = useSWR<Evals>("/v1/model/evals", getJSON);

  if (error) return <ErrorState error={error} />;

  const comparison = m && [
    { metric: "ROC-AUC", baseline: m.baseline_logreg.roc_auc, lightgbm: m.lightgbm.roc_auc },
    { metric: "PR-AUC", baseline: m.baseline_logreg.pr_auc, lightgbm: m.lightgbm.pr_auc },
    { metric: "Precision@10%", baseline: m.baseline_logreg.precision_at_10pct, lightgbm: m.lightgbm.precision_at_10pct },
    { metric: "Recall@10%", baseline: m.baseline_logreg.recall_at_10pct, lightgbm: m.lightgbm.recall_at_10pct },
    { metric: "Denied $ caught", baseline: m.baseline_logreg.denied_dollars_caught_at_10pct, lightgbm: m.lightgbm.denied_dollars_caught_at_10pct },
  ];
  const importance = shap?.slice(0, 12).map((s) => ({ feature: FEATURE_LABELS[s.feature] ?? s.feature, value: s.mean_abs_shap }));
  const modes = evals?.retrieval?.modes;
  const bestMrr = modes ? Math.max(...Object.values(modes).map((x) => x["mrr@10"])) : 0;

  return (
    <>
      <PageHeader
        title="Models & evaluation"
        description="Every component is measured on data it never trained on: the denial model on a future time window, retrieval on 48 labeled questions, the LLM on answerable and unanswerable questions."
      />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {m ? (
          <>
            <Stat label="ROC-AUC (test)" value={m.lightgbm.roc_auc.toFixed(3)} hint={`baseline ${m.baseline_logreg.roc_auc.toFixed(3)}`} />
            <Stat label="PR-AUC (test)" value={m.lightgbm.pr_auc.toFixed(3)} hint={`denial rate ${pct(m.lightgbm.denial_rate)}`} />
            <Stat label="Precision at top 10%" value={pct(m.lightgbm.precision_at_10pct)} hint="of flagged claims are real denials" />
            <Stat label="Scoring latency" value={`${m.lightgbm_single_claim_latency_ms.toFixed(1)} ms`} hint="single claim, CPU" />
          </>
        ) : Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-[98px] rounded-xl" />)}
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        {m && comparison ? (
          <ChartCard
            title="LightGBM vs logistic-regression baseline"
            subtitle={`Test set: ${num(m.split.n_test)} claims submitted after ${m.split.valid_end}`}
            rows={comparison}
            columns={[
              { key: "metric", label: "Metric" },
              { key: "baseline", label: "Baseline", format: (v) => pct(v) },
              { key: "lightgbm", label: "LightGBM", format: (v) => pct(v) },
            ]}
          >
            <CompareBars
              data={comparison} category="metric"
              a={{ key: "baseline", label: "Logistic regression" }} b={{ key: "lightgbm", label: "LightGBM" }}
              format={(v) => pct(v, 0)}
            />
          </ChartCard>
        ) : <Skeleton className="h-[330px] rounded-xl" />}

        {m ? (
          <ChartCard
            title="Test AUC by month: drift after a payer rule change"
            subtitle="The Commercial HMO began requiring prior auth for therapy on Oct 1, 2025"
            rows={m.lightgbm_monthly_test_auc}
            columns={[
              { key: "month", label: "Service month" },
              { key: "n", label: "Claims", format: num },
              { key: "denial_rate", label: "Denial rate", format: (v) => pct(v) },
              { key: "roc_auc", label: "AUC", format: (v) => v.toFixed(3) },
            ]}
          >
            <TrendLine
              data={m.lightgbm_monthly_test_auc} x="month" y="roc_auc" seriesLabel="ROC-AUC"
              yFormat={(v) => v.toFixed(2)} xFormat={monthLabel} event={{ x: "2025-10", label: "Rule change" }}
              domain={[0.8, 0.95]}
            />
          </ChartCard>
        ) : <Skeleton className="h-[330px] rounded-xl" />}
      </div>

      <div className="mt-4">
        {importance ? (
          <ChartCard
            title="What drives denials (SHAP)"
            subtitle="Mean absolute SHAP value on test claims: average impact on the log-odds of denial"
            rows={importance}
            height={340}
            columns={[{ key: "feature", label: "Feature" }, { key: "value", label: "Mean |SHAP|", format: (v) => v.toFixed(3) }]}
          >
            <HBar data={importance} category="feature" value="value" format={(v) => v.toFixed(2)} seriesLabel="Mean |SHAP|" categoryWidth={210} />
          </ChartCard>
        ) : <Skeleton className="h-[400px] rounded-xl" />}
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader
            title="Retrieval quality"
            subtitle={evals?.retrieval ? `${evals.retrieval.n_questions} labeled questions over 1,577 passages · hit@k = relevant passage in top k` : "Run python -m claims_intel.rag.evaluate"}
          />
          {modes && (
            <div className="overflow-x-auto px-5 pb-4">
              <table className="tabular w-full text-sm">
                <thead className="text-left text-xs text-ink-2">
                  <tr>
                    <th className="py-1.5 font-medium">Method</th>
                    <th className="py-1.5 text-right font-medium">hit@1</th>
                    <th className="py-1.5 text-right font-medium">hit@5</th>
                    <th className="py-1.5 text-right font-medium">MRR</th>
                    <th className="py-1.5 text-right font-medium">Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(modes).map(([mode, r]) => (
                    <tr key={mode} className={cn("border-t border-line", r["mrr@10"] === bestMrr && "font-medium")}>
                      <td className="py-2 text-ink">{MODE_LABELS[mode] ?? mode}</td>
                      <td className="py-2 text-right">{pct(r["hit@1"], 0)}</td>
                      <td className="py-2 text-right">{pct(r["hit@5"], 0)}</td>
                      <td className="py-2 text-right">{r["mrr@10"].toFixed(3)}</td>
                      <td className="py-2 text-right text-ink-2">{r.median_latency_ms.toFixed(0)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>

        <Card>
          <CardHeader
            title="Answer generation"
            subtitle="Cites a relevant passage on answerable questions; abstains on 20 out-of-scope ones"
          />
          {evals && evals.generation.length > 0 ? (
            <div className="overflow-x-auto px-5 pb-4">
              <table className="tabular w-full text-sm">
                <thead className="text-left text-xs text-ink-2">
                  <tr>
                    <th className="py-1.5 font-medium">Generator</th>
                    <th className="py-1.5 text-right font-medium">Cites relevant</th>
                    <th className="py-1.5 text-right font-medium">Citation precision</th>
                    <th className="py-1.5 text-right font-medium">Abstains correctly</th>
                  </tr>
                </thead>
                <tbody>
                  {evals.generation.map((g) => (
                    <tr key={g.label} className="border-t border-line">
                      <td className="py-2 text-ink">
                        {g.backend === "extractive" ? "Extractive (no LLM)" : `${g.base.split("/").pop()}${g.adapter ? " + LoRA" : ""}`}
                        {g.retrieval_mode && (
                          <span className="ml-1.5 text-xs text-ink-3">
                            {g.retrieval_mode === "hybrid_rerank" ? "· with reranker" : "· hybrid search (live server)"}
                          </span>
                        )}
                      </td>
                      <td className="py-2 text-right">{pct(g.cites_relevant, 0)}</td>
                      <td className="py-2 text-right">{pct(g.citation_precision, 0)}</td>
                      <td className="py-2 text-right">{pct(g.correct_abstention_rate, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!evals.generation.some((g) => g.adapter) && (
                <p className="mt-3 text-xs text-ink-3">
                  Extractive answers copy sentences from the sources, so they cannot invent rules. The live server skips the
                  reranker to fit its free 512 MB instance.
                </p>
              )}
            </div>
          ) : (
            <p className="px-5 pb-4 text-sm text-ink-2">No generation evaluations yet.</p>
          )}
        </Card>
      </div>
    </>
  );
}
