"use client";

import { ArrowDownRight, ArrowUpRight, Lightbulb, Minus, Plus, RefreshCw, Wand2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import useSWR from "swr";
import { Button, Card, CardHeader, ErrorState, PageHeader, Pill, RiskBadge, RiskBar, Skeleton } from "@/components/ui";
import { getJSON, postJSON, toClaim, type Claim, type SampleClaim, type Score } from "@/lib/api";
import { cn, PAYER_NAMES, pct, usd } from "@/lib/format";

type Row = { sample: SampleClaim; score: Score };

async function loadScored(seed: number): Promise<Row[]> {
  const samples = await getJSON<SampleClaim[]>(`/v1/claims/samples?n=40&risky_only=true&seed=${seed}`);
  const scores = await postJSON<Score[]>("/v1/claims/score-batch", samples.map(toClaim));
  return samples
    .map((sample, i) => ({ sample, score: scores[i] }))
    .sort((a, b) => b.score.denial_probability - a.score.denial_probability);
}

const TOGGLES: { key: keyof Claim; label: string; good: boolean }[] = [
  { key: "prior_auth_obtained", label: "Prior authorization obtained", good: true },
  { key: "in_network", label: "Provider in network", good: true },
  { key: "referral_on_file", label: "Referral on file", good: true },
  { key: "eligibility_verified", label: "Eligibility verified", good: true },
  { key: "has_modifier", label: "Modifier billed", good: false },
];

function Toggle({ checked, onChange, label }: { checked: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <label className="flex cursor-pointer items-center justify-between gap-3 py-1.5 text-sm text-ink">
      {label}
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={cn("relative h-5 w-9 rounded-full transition-colors", checked ? "bg-accent" : "bg-surface-2 ring-1 ring-line")}
      >
        <span className={cn("absolute top-0.5 size-4 rounded-full bg-white shadow transition-all", checked ? "left-[18px]" : "left-0.5")} />
      </button>
    </label>
  );
}

function ClaimDetail({ row }: { row: Row }) {
  const original = useMemo(() => toClaim(row.sample), [row]);
  const [draft, setDraft] = useState<Claim>(original);
  const [live, setLive] = useState<{ key: string; score: Score } | null>(null);
  const [busy, setBusy] = useState(false);
  const draftKey = JSON.stringify(draft);
  const edited = draftKey !== JSON.stringify(original);
  // Show the re-scored result only when it belongs to the current draft.
  const score = edited && live?.key === draftKey ? live.score : row.score;

  useEffect(() => {
    if (!edited) return;
    const t = setTimeout(async () => {
      setBusy(true);
      try {
        setLive({ key: draftKey, score: await postJSON<Score>("/v1/claims/score", JSON.parse(draftKey)) });
      } finally {
        setBusy(false);
      }
    }, 150);
    return () => clearTimeout(t);
  }, [draftKey, edited]);

  const delta = score.denial_probability - row.score.denial_probability;
  const c = row.sample;

  return (
    <Card className="lg:sticky lg:top-6">
      <div className="border-b border-line px-5 py-4">
        <div className="flex items-center justify-between">
          <p className="font-mono text-xs text-ink-2">{c.claim_id}</p>
          <RiskBadge level={score.risk_level} />
        </div>
        <div className="mt-3 flex items-end gap-3">
          <p className={cn("text-4xl font-semibold tracking-tight", busy && "opacity-50")}>{pct(score.denial_probability, 0)}</p>
          <p className="pb-1.5 text-sm text-ink-2">chance of denial</p>
          {edited && Math.abs(delta) >= 0.005 && (
            <span className={cn("mb-1.5 ml-auto inline-flex items-center gap-0.5 rounded-md px-1.5 py-0.5 text-xs font-medium",
              delta < 0 ? "bg-good-soft text-good-ink" : "bg-critical-soft text-critical-ink")}>
              {delta < 0 ? <ArrowDownRight className="size-3.5" aria-hidden /> : <ArrowUpRight className="size-3.5" aria-hidden />}
              {delta > 0 ? "+" : ""}{(delta * 100).toFixed(0)} pts
            </span>
          )}
        </div>
        <dl className="mt-4 grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
          <div><dt className="text-ink-3">Payer</dt><dd className="text-ink">{PAYER_NAMES[c.payer_id]}</dd></div>
          <div><dt className="text-ink-3">Billed</dt><dd className="tabular text-ink">{usd(c.billed_amount)}</dd></div>
          <div><dt className="text-ink-3">Procedure / diagnosis</dt><dd className="font-mono text-ink">{c.cpt_code} · {c.icd10_code}</dd></div>
          <div><dt className="text-ink-3">Service → submitted</dt><dd className="tabular text-ink">{c.service_date} → {c.submission_date}</dd></div>
          <div>
            <dt className="text-ink-3">Actual outcome</dt>
            <dd className={c.status === "denied" ? "text-critical-ink" : "text-good-ink"}>
              {c.status === "denied" ? `Denied ${c.denial_reason_code}` : "Paid"}
            </dd>
          </div>
          <div><dt className="text-ink-3">Scored in</dt><dd className="tabular text-ink">{score.latency_ms.toFixed(0)} ms</dd></div>
        </dl>
      </div>

      <div className="border-b border-line px-5 py-4">
        <p className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-ink-2 uppercase">
          <Lightbulb className="size-3.5" aria-hidden /> Why this claim is at risk
        </p>
        {score.reasons.length === 0 ? (
          <p className="mt-2 text-sm text-ink-2">No strong denial drivers found.</p>
        ) : (
          <ul className="mt-2 space-y-3">
            {score.reasons.map((r) => (
              <li key={r.feature} className="text-sm">
                <div className="flex items-start gap-2">
                  {r.denial_code && <Pill className="mt-0.5 shrink-0">{r.denial_code}</Pill>}
                  <p className="text-ink">{r.message}</p>
                </div>
                {r.fix && <p className="mt-1 pl-0.5 text-xs text-ink-2">→ {r.fix}</p>}
              </li>
            ))}
          </ul>
        )}
      </div>

      <div className="px-5 py-4">
        <div className="flex items-center justify-between">
          <p className="flex items-center gap-1.5 text-xs font-semibold tracking-wide text-ink-2 uppercase">
            <Wand2 className="size-3.5" aria-hidden /> What-if: fix the claim
          </p>
          {edited && <Button variant="ghost" className="px-2 py-0.5 text-xs" onClick={() => setDraft(original)}>Reset</Button>}
        </div>
        <div className="mt-2 divide-y divide-line">
          {TOGGLES.map((t) => (
            <Toggle
              key={t.key}
              label={t.label}
              checked={Boolean(draft[t.key])}
              onChange={(v) => setDraft({ ...draft, [t.key]: v })}
            />
          ))}
          <div className="flex items-center justify-between py-1.5 text-sm">
            Missing or invalid fields
            <div className="flex items-center gap-2">
              <button aria-label="Fewer missing fields" className="rounded-md border border-line p-1 hover:bg-surface-2"
                onClick={() => setDraft({ ...draft, missing_fields_count: Math.max(0, draft.missing_fields_count - 1) })}>
                <Minus className="size-3" />
              </button>
              <span className="tabular w-4 text-center">{draft.missing_fields_count}</span>
              <button aria-label="More missing fields" className="rounded-md border border-line p-1 hover:bg-surface-2"
                onClick={() => setDraft({ ...draft, missing_fields_count: draft.missing_fields_count + 1 })}>
                <Plus className="size-3" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </Card>
  );
}

export default function ClaimsPage() {
  const [seed, setSeed] = useState(1);
  const { data, error, isLoading } = useSWR(["scored", seed], () => loadScored(seed), { revalidateOnFocus: false });
  const [selected, setSelected] = useState<string | null>(null);

  const row = data?.find((r) => r.sample.claim_id === selected) ?? data?.[0];
  const flagged = data?.filter((r) => r.score.risk_level !== "low") ?? [];
  const caught = flagged.filter((r) => r.sample.status === "denied").length;
  const denied = data?.filter((r) => r.sample.status === "denied").length ?? 0;

  if (error) return <ErrorState error={error} />;

  return (
    <>
      <PageHeader
        title="Claim risk"
        description="Held-out claims from Jul to Dec 2025, which the model never saw in training. Scores arrive with the reasons behind them and the fix for each."
        action={
          <Button variant="outline" onClick={() => { setSeed(seed + 1); setSelected(null); }} disabled={isLoading}>
            <RefreshCw className={cn("size-4", isLoading && "animate-spin")} aria-hidden /> New batch
          </Button>
        }
      />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_380px]">
        <Card className="overflow-hidden">
          <CardHeader
            title="Pre-submission queue"
            subtitle={data ? `${flagged.length} of ${data.length} claims flagged · flags caught ${caught} of ${denied} actual denials` : "Scoring claims…"}
          />
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="border-y border-line bg-surface-2 text-left text-xs text-ink-2">
                <tr>
                  <th className="px-5 py-2 font-medium">Claim</th>
                  <th className="px-3 py-2 font-medium">Payer</th>
                  <th className="px-3 py-2 font-medium">Procedure</th>
                  <th className="px-3 py-2 text-right font-medium">Billed</th>
                  <th className="px-3 py-2 font-medium">Denial risk</th>
                  <th className="px-3 py-2 font-medium">Actual</th>
                </tr>
              </thead>
              <tbody>
                {isLoading || !data
                  ? Array.from({ length: 10 }).map((_, i) => (
                      <tr key={i} className="border-b border-line"><td colSpan={6} className="px-5 py-3"><Skeleton className="h-4" /></td></tr>
                    ))
                  : data.map((r) => {
                      const active = r === row;
                      return (
                        <tr
                          key={r.sample.claim_id}
                          onClick={() => setSelected(r.sample.claim_id)}
                          className={cn("cursor-pointer border-b border-line transition-colors", active ? "bg-accent-soft" : "hover:bg-surface-2")}
                        >
                          <td className="px-5 py-2.5 font-mono text-xs text-ink-2">{r.sample.claim_id}</td>
                          <td className="whitespace-nowrap px-3 py-2.5 text-ink">{PAYER_NAMES[r.sample.payer_id]}</td>
                          <td className="px-3 py-2.5 font-mono text-xs text-ink">{r.sample.cpt_code}</td>
                          <td className="tabular px-3 py-2.5 text-right text-ink">{usd(r.sample.billed_amount)}</td>
                          <td className="px-3 py-2.5">
                            <div className="flex items-center gap-2">
                              <RiskBar value={r.score.denial_probability} level={r.score.risk_level} />
                              <RiskBadge level={r.score.risk_level} compact />
                            </div>
                          </td>
                          <td className="whitespace-nowrap px-3 py-2.5 text-xs">
                            {r.sample.status === "denied"
                              ? <span className="text-critical-ink">Denied <span className="font-mono">{r.sample.denial_reason_code}</span></span>
                              : <span className="text-ink-3">Paid</span>}
                          </td>
                        </tr>
                      );
                    })}
              </tbody>
            </table>
          </div>
        </Card>
        {row ? <ClaimDetail key={row.sample.claim_id} row={row} /> : <Skeleton className="h-[560px] rounded-xl" />}
      </div>
    </>
  );
}
