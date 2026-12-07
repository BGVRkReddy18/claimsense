"use client";

import { useState, type ReactNode } from "react";
import {
  Bar, BarChart, CartesianGrid, LabelList, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { Card, CardHeader } from "@/components/ui";
import { cn } from "@/lib/format";

const AXIS = { stroke: "var(--axis)", fontSize: 11, tickLine: false } as const;
const TICK = { fill: "var(--ink-2)", fontSize: 11 };

type Row = Record<string, string | number>;
type Column = { key: string; label: string; format?: (v: number) => string };

/** Card with a Chart/Table switch: every chart ships with a table view of the same data. */
export function ChartCard({
  title, subtitle, rows, columns, children, height = 260, footer,
}: {
  title: string; subtitle?: ReactNode; rows: Row[]; columns: Column[]; children: ReactNode;
  height?: number; footer?: ReactNode;
}) {
  const [view, setView] = useState<"chart" | "table">("chart");
  return (
    <Card>
      <CardHeader
        title={title}
        subtitle={subtitle}
        action={
          <div className="flex rounded-lg border border-line p-0.5 text-xs" role="tablist" aria-label="View">
            {(["chart", "table"] as const).map((v) => (
              <button
                key={v}
                role="tab"
                aria-selected={view === v}
                onClick={() => setView(v)}
                className={cn("rounded-md px-2 py-0.5 capitalize", view === v ? "bg-surface-2 font-medium text-ink" : "text-ink-3")}
              >
                {v}
              </button>
            ))}
          </div>
        }
      />
      <div className="px-3 pb-4" style={{ minHeight: height }}>
        {view === "chart" ? (
          <div style={{ height }}>{children}</div>
        ) : (
          <div className="max-h-[320px] overflow-auto px-2">
            <table className="w-full text-xs">
              <thead className="sticky top-0 bg-surface text-left text-ink-2">
                <tr>{columns.map((c) => <th key={c.key} className="py-1.5 pr-3 font-medium">{c.label}</th>)}</tr>
              </thead>
              <tbody className="tabular">
                {rows.map((r, i) => (
                  <tr key={i} className="border-t border-line">
                    {columns.map((c) => (
                      <td key={c.key} className="py-1.5 pr-3 text-ink">
                        {c.format && typeof r[c.key] === "number" ? c.format(r[c.key] as number) : r[c.key]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
      {footer && <div className="border-t border-line px-5 py-3 text-xs text-ink-2">{footer}</div>}
    </Card>
  );
}

function TooltipBox({ title, items }: { title?: string; items: { label: string; value: string; color?: string }[] }) {
  return (
    <div className="rounded-lg border border-line bg-surface px-3 py-2 text-xs shadow-lg">
      {title && <p className="mb-1 font-medium text-ink">{title}</p>}
      {items.map((it) => (
        <div key={it.label} className="flex items-center gap-2 text-ink-2">
          {it.color && <span className="size-2 rounded-full" style={{ background: it.color }} aria-hidden />}
          <span>{it.label}</span>
          <span className="tabular ml-auto pl-3 font-medium text-ink">{it.value}</span>
        </div>
      ))}
    </div>
  );
}

/** Single-series trend line with an optional annotated event. */
export function TrendLine({
  data, x, y, yFormat, xFormat, seriesLabel, event, domain,
}: {
  data: Row[]; x: string; y: string; yFormat: (v: number) => string; xFormat?: (v: string) => string;
  seriesLabel: string; event?: { x: string; label: string }; domain?: [number | "auto", number | "auto"];
}) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 16, right: 16, bottom: 0, left: 0 }}>
        <CartesianGrid vertical={false} stroke="var(--grid)" />
        <XAxis dataKey={x} {...AXIS} tick={TICK} tickFormatter={xFormat} minTickGap={24} />
        <YAxis {...AXIS} axisLine={false} tick={TICK} tickFormatter={yFormat} width={48} domain={domain ?? ["auto", "auto"]} />
        {event && (
          <ReferenceLine
            x={event.x}
            stroke="var(--ink-3)"
            strokeDasharray="4 4"
            label={{ value: event.label, position: "insideTopRight", fill: "var(--ink-2)", fontSize: 11 }}
          />
        )}
        <Tooltip
          cursor={{ stroke: "var(--axis)", strokeWidth: 1 }}
          content={({ active, payload, label }) =>
            active && payload?.length ? (
              <TooltipBox
                title={xFormat ? xFormat(String(label)) : String(label)}
                items={[{ label: seriesLabel, value: yFormat(Number(payload[0].value)), color: "var(--series-1)" }]}
              />
            ) : null
          }
        />
        <Line
          isAnimationActive={false} type="monotone" dataKey={y} stroke="var(--series-1)" strokeWidth={2} dot={false}
          activeDot={{ r: 4.5, stroke: "var(--surface)", strokeWidth: 2 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

/** Horizontal bars for one measure across categories, sorted by the caller. */
export function HBar({
  data, category, value, format, seriesLabel, categoryWidth = 120, detail,
}: {
  data: Row[]; category: string; value: string; format: (v: number) => string; seriesLabel: string;
  categoryWidth?: number; detail?: (row: Row) => string;
}) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: 56, bottom: 0, left: 0 }} barCategoryGap={4}>
        <XAxis type="number" hide domain={[0, "dataMax"]} />
        <YAxis type="category" dataKey={category} {...AXIS} axisLine={false} tick={TICK} width={categoryWidth} />
        <Tooltip
          cursor={{ fill: "var(--surface-2)" }}
          content={({ active, payload }) =>
            active && payload?.length ? (
              <TooltipBox
                title={String(payload[0].payload[category])}
                items={[
                  { label: seriesLabel, value: format(Number(payload[0].value)), color: "var(--series-1)" },
                  ...(detail ? [{ label: "Detail", value: detail(payload[0].payload as Row) }] : []),
                ]}
              />
            ) : null
          }
        />
        <Bar isAnimationActive={false} dataKey={value} fill="var(--series-1)" radius={[0, 4, 4, 0]} maxBarSize={18}>
          <LabelList dataKey={value} position="right" formatter={(v) => format(Number(v))} fill="var(--ink-2)" fontSize={11} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Two-series comparison (e.g. baseline vs model) with a legend and direct value labels. */
export function CompareBars({
  data, category, a, b, format, domain,
}: {
  data: Row[]; category: string; a: { key: string; label: string }; b: { key: string; label: string };
  format: (v: number) => string; domain?: [number, number];
}) {
  return (
    <div className="flex h-full flex-col">
      <div className="flex gap-4 px-2 pb-2 text-xs text-ink-2">
        {[{ ...a, color: "var(--series-2)" }, { ...b, color: "var(--series-1)" }].map((s) => (
          <span key={s.key} className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-sm" style={{ background: s.color }} aria-hidden />
            {s.label}
          </span>
        ))}
      </div>
      <div className="min-h-0 flex-1">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 18, right: 8, bottom: 0, left: 0 }} barGap={2} barCategoryGap="28%">
            <CartesianGrid vertical={false} stroke="var(--grid)" />
            <XAxis dataKey={category} {...AXIS} tick={TICK} />
            <YAxis {...AXIS} axisLine={false} tick={TICK} tickFormatter={format} width={44} domain={domain ?? [0, 1]} />
            <Tooltip
              cursor={{ fill: "var(--surface-2)" }}
              content={({ active, payload, label }) =>
                active && payload?.length ? (
                  <TooltipBox
                    title={String(label)}
                    items={payload.map((p, i) => ({
                      label: i === 0 ? a.label : b.label,
                      value: format(Number(p.value)),
                      color: i === 0 ? "var(--series-2)" : "var(--series-1)",
                    }))}
                  />
                ) : null
              }
            />
            <Bar isAnimationActive={false} dataKey={a.key} fill="var(--series-2)" radius={[4, 4, 0, 0]} maxBarSize={28}>
              <LabelList dataKey={a.key} position="top" formatter={(v) => format(Number(v))} fill="var(--ink-2)" fontSize={10} />
            </Bar>
            <Bar isAnimationActive={false} dataKey={b.key} fill="var(--series-1)" radius={[4, 4, 0, 0]} maxBarSize={28}>
              <LabelList dataKey={b.key} position="top" formatter={(v) => format(Number(v))} fill="var(--ink)" fontSize={10} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
