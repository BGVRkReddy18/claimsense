import { AlertOctagon, AlertTriangle, CheckCircle2 } from "lucide-react";
import type { ReactNode } from "react";
import { cn } from "@/lib/format";

export function Card({ className, children }: { className?: string; children: ReactNode }) {
  return (
    <section className={cn("rounded-xl border border-line bg-surface shadow-[0_1px_2px_rgba(0,0,0,0.04)]", className)}>
      {children}
    </section>
  );
}

export function CardHeader({ title, subtitle, action }: { title: string; subtitle?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex items-start justify-between gap-4 px-5 pt-4 pb-3">
      <div>
        <h2 className="text-sm font-semibold text-ink">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-ink-2">{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

export function PageHeader({ title, description, action }: { title: string; description: string; action?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-ink">{title}</h1>
        <p className="mt-1 max-w-2xl text-sm text-ink-2">{description}</p>
      </div>
      {action}
    </div>
  );
}

export function Stat({ label, value, hint }: { label: string; value: string; hint?: ReactNode }) {
  return (
    <Card className="px-5 py-4">
      <p className="text-xs font-medium text-ink-2">{label}</p>
      <p className="mt-1.5 text-2xl font-semibold tracking-tight text-ink">{value}</p>
      {hint && <p className="mt-1 text-xs text-ink-3">{hint}</p>}
    </Card>
  );
}

const RISK = {
  low: { label: "Low risk", icon: CheckCircle2, cls: "bg-good-soft text-good-ink", dot: "bg-good" },
  medium: { label: "Medium risk", icon: AlertTriangle, cls: "bg-warning-soft text-warning-ink", dot: "bg-warning" },
  high: { label: "High risk", icon: AlertOctagon, cls: "bg-critical-soft text-critical-ink", dot: "bg-critical" },
} as const;

export function RiskBadge({ level, compact }: { level: keyof typeof RISK; compact?: boolean }) {
  const r = RISK[level];
  const Icon = r.icon;
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium", r.cls)}>
      <Icon className="size-3.5" aria-hidden />
      {compact ? r.label.split(" ")[0] : r.label}
    </span>
  );
}

export function RiskBar({ value, level }: { value: number; level: keyof typeof RISK }) {
  return (
    <div className="flex items-center gap-2">
      <div className="h-1.5 w-20 overflow-hidden rounded-full bg-surface-2" aria-hidden>
        <div className={cn("h-full rounded-full", RISK[level].dot)} style={{ width: `${Math.max(3, value * 100)}%` }} />
      </div>
      <span className="tabular w-10 text-right text-xs font-medium text-ink">{(value * 100).toFixed(0)}%</span>
    </div>
  );
}

export function Pill({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={cn("inline-flex items-center rounded-md border border-line bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] text-ink-2", className)}>
      {children}
    </span>
  );
}

export function Button({
  children, onClick, variant = "primary", disabled, type = "button", className,
}: {
  children: ReactNode; onClick?: () => void; variant?: "primary" | "ghost" | "outline";
  disabled?: boolean; type?: "button" | "submit"; className?: string;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={cn(
        "inline-flex items-center justify-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-50",
        variant === "primary" && "bg-accent text-accent-ink hover:opacity-90",
        variant === "outline" && "border border-line bg-surface text-ink hover:bg-surface-2",
        variant === "ghost" && "text-ink-2 hover:bg-surface-2 hover:text-ink",
        className,
      )}
    >
      {children}
    </button>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("animate-pulse rounded-md bg-surface-2", className)} />;
}

export function ErrorState({ error }: { error: Error }) {
  return (
    <Card className="p-6 text-sm">
      <p className="font-medium text-critical-ink">Could not reach the API</p>
      <p className="mt-1 text-ink-2">{error.message}. Start the backend with <code className="font-mono">uvicorn claims_intel.api.main:app --port 8000</code>.</p>
    </Card>
  );
}
