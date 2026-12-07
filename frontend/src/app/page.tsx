"use client";

import { ArrowRight, TriangleAlert } from "lucide-react";
import Link from "next/link";
import useSWR from "swr";
import { ChartCard, HBar, TrendLine } from "@/components/charts";
import { Card, ErrorState, PageHeader, Skeleton, Stat } from "@/components/ui";
import { getJSON, type MetricsReport, type Overview } from "@/lib/api";
import { monthLabel, num, pct, usd } from "@/lib/format";

export default function OverviewPage() {
  const { data, error } = useSWR<Overview>("/v1/analytics/overview", getJSON);
  const { data: metrics } = useSWR<MetricsReport>("/v1/model/metrics", getJSON);

  if (error) return <ErrorState error={error} />;

  const lgbm = metrics?.lightgbm;
  const drift = metrics?.lightgbm_monthly_test_auc;
  const before = drift?.find((m) => m.month === "2025-09")?.roc_auc;
  const after = drift?.find((m) => m.month === "2025-10")?.roc_auc;

  return (
    <>
      <PageHeader
        title="Denial overview"
        description="Two years of claims across four payers. Denials cost practices time and revenue; the model flags risky claims before they are submitted."
        action={
          <Link href="/claims" className="inline-flex items-center gap-1.5 rounded-lg bg-accent px-3 py-1.5 text-sm font-medium text-accent-ink hover:opacity-90">
            Score claims <ArrowRight className="size-4" aria-hidden />
          </Link>
        }
      />

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {data ? (
          <>
            <Stat label="Claims analyzed" value={num(data.kpis.claims)} hint="Jan 2024 to Dec 2025" />
            <Stat label="Denial rate" value={pct(data.kpis.denial_rate)} hint="Industry range: 10 to 20%" />
            <Stat label="Denied charges" value={usd(data.kpis.denied_dollars, true)} hint={`of ${usd(data.kpis.billed_dollars, true)} billed`} />
            <Stat
              label="Denials caught in top 10%"
              value={lgbm ? pct(lgbm.recall_at_10pct, 0) : "–"}
              hint={lgbm ? `${pct(lgbm.precision_at_10pct, 0)} of flagged claims are true denials` : undefined}
            />
          </>
        ) : (
          Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-[98px] rounded-xl" />)
        )}
      </div>

      {before && after && (
        <Card className="mt-4 flex items-start gap-3 border-warning/40 bg-warning-soft px-5 py-3.5">
          <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning-ink" aria-hidden />
          <div className="text-sm">
            <p className="font-medium text-ink">Drift detected: model accuracy dropped in October 2025</p>
            <p className="mt-0.5 text-ink-2">
              Test AUC fell from {before.toFixed(3)} to {after.toFixed(3)} after the Commercial HMO began requiring prior
              authorization for physical therapy, a rule absent from the training data.{" "}
              <Link href="/assistant?q=Why%20are%20physical%20therapy%20claims%20for%20Commercial%20HMO%20members%20being%20denied%20since%20October%202025%3F" className="font-medium text-accent hover:underline">
                Ask the assistant why
              </Link>
            </p>
          </div>
        </Card>
      )}

      <div className="mt-4 grid gap-4 lg:grid-cols-5">
        <div className="lg:col-span-3">
          {data ? (
            <ChartCard
              title="Denial rate by month of service"
              subtitle="Share of claims denied on first submission"
              rows={data.by_month}
              columns={[
                { key: "month", label: "Month" },
                { key: "claims", label: "Claims", format: num },
                { key: "denial_rate", label: "Denial rate", format: (v) => pct(v) },
              ]}
            >
              <TrendLine
                data={data.by_month} x="month" y="denial_rate" seriesLabel="Denial rate"
                yFormat={(v) => pct(v, 1)} xFormat={monthLabel} event={{ x: "2025-10", label: "HMO therapy rule" }}
              />
            </ChartCard>
          ) : <Skeleton className="h-[330px] rounded-xl" />}
        </div>
        <div className="lg:col-span-2">
          {data ? (
            <ChartCard
              title="Denials by reason"
              subtitle="CARC denial codes, by number of claims"
              rows={data.by_reason}
              columns={[
                { key: "code", label: "Code" },
                { key: "description", label: "Meaning" },
                { key: "claims", label: "Claims", format: num },
                { key: "dollars", label: "Charges", format: (v) => usd(v, true) },
              ]}
            >
              <HBar
                data={data.by_reason} category="code" value="claims" format={num} seriesLabel="Denied claims"
                categoryWidth={60} detail={(r) => String(r.description).slice(0, 48)}
              />
            </ChartCard>
          ) : <Skeleton className="h-[330px] rounded-xl" />}
        </div>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        {data ? (
          <>
            <ChartCard
              title="Denial rate by payer"
              rows={data.by_payer}
              height={180}
              columns={[
                { key: "payer_name", label: "Payer" },
                { key: "claims", label: "Claims", format: num },
                { key: "denial_rate", label: "Denial rate", format: (v) => pct(v) },
              ]}
            >
              <HBar data={data.by_payer} category="payer_name" value="denial_rate" format={(v) => pct(v)} seriesLabel="Denial rate" categoryWidth={140} />
            </ChartCard>
            <ChartCard
              title="Denial rate by specialty"
              rows={data.by_specialty}
              height={180}
              columns={[
                { key: "specialty", label: "Specialty" },
                { key: "claims", label: "Claims", format: num },
                { key: "denial_rate", label: "Denial rate", format: (v) => pct(v) },
              ]}
            >
              <HBar
                data={data.by_specialty.map((s) => ({ ...s, specialty: s.specialty.replace("_", " ") }))}
                category="specialty" value="denial_rate" format={(v) => pct(v)} seriesLabel="Denial rate" categoryWidth={140}
              />
            </ChartCard>
          </>
        ) : (
          <>
            <Skeleton className="h-[250px] rounded-xl" />
            <Skeleton className="h-[250px] rounded-xl" />
          </>
        )}
      </div>
    </>
  );
}
