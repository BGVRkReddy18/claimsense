"use client";

import { Activity, BotMessageSquare, Code, FileSearch, Gauge } from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import type { ReactNode } from "react";
import useSWR from "swr";
import { getJSON } from "@/lib/api";
import { cn } from "@/lib/format";

const NAV = [
  { href: "/", label: "Overview", icon: Gauge },
  { href: "/claims", label: "Claim Risk", icon: FileSearch },
  { href: "/assistant", label: "Billing Assistant", icon: BotMessageSquare },
  { href: "/model", label: "Models & Evals", icon: Activity },
];

function ApiStatus() {
  const { data, error } = useSWR<{ status: string; model_version: string }>("/health", getJSON, {
    refreshInterval: 30_000,
  });
  const ok = data?.status === "ok" && !error;
  return (
    <div className="flex items-center gap-2 text-xs text-ink-2" title={data?.model_version}>
      <span className={cn("size-2 rounded-full", ok ? "bg-good" : error ? "bg-critical" : "bg-warning")} aria-hidden />
      {ok ? "API online" : error ? "API offline" : "Connecting"}
    </div>
  );
}

export function AppShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  return (
    <div className="flex min-h-screen">
      <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-line bg-surface md:flex">
        <div className="flex items-center gap-2.5 px-5 py-5">
          <div className="grid size-8 place-items-center rounded-lg bg-accent text-accent-ink">
            <svg viewBox="0 0 24 24" className="size-4.5" fill="none" stroke="currentColor" strokeWidth={2.2} aria-hidden>
              <path d="M4 12h4l2-5 4 10 2-5h4" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </div>
          <div className="leading-tight">
            <p className="text-sm font-semibold text-ink">ClaimSense</p>
            <p className="text-[11px] text-ink-3">Claims Intelligence</p>
          </div>
        </div>
        <nav className="flex flex-1 flex-col gap-0.5 px-3">
          {NAV.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? path === "/" : path.startsWith(href);
            return (
              <Link
                key={href}
                href={href}
                className={cn(
                  "flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition-colors",
                  active ? "bg-accent-soft font-medium text-accent" : "text-ink-2 hover:bg-surface-2 hover:text-ink",
                )}
              >
                <Icon className="size-4" aria-hidden />
                {label}
              </Link>
            );
          })}
        </nav>
        <div className="space-y-3 border-t border-line px-5 py-4">
          <ApiStatus />
          <p className="text-[11px] leading-relaxed text-ink-3">
            Synthetic claims built on real ICD-10, CPT and CARC codes. Knowledge base: public CMS manuals.
          </p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-line bg-surface px-4 py-3 md:hidden">
          <p className="text-sm font-semibold">ClaimSense</p>
          <ApiStatus />
        </header>
        <nav className="flex gap-1 overflow-x-auto border-b border-line bg-surface px-3 py-2 md:hidden">
          {NAV.map(({ href, label }) => (
            <Link key={href} href={href} className={cn("whitespace-nowrap rounded-md px-2.5 py-1 text-xs",
              (href === "/" ? path === "/" : path.startsWith(href)) ? "bg-accent-soft text-accent" : "text-ink-2")}>
              {label}
            </Link>
          ))}
        </nav>
        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 md:px-8 md:py-8">{children}</main>
        <footer className="flex items-center justify-between border-t border-line px-8 py-4 text-xs text-ink-3">
          <span>Demo project · not for clinical or billing decisions</span>
          <a href="https://github.com/BGVRkReddy18/claimsense" className="inline-flex items-center gap-1 hover:text-ink" target="_blank" rel="noreferrer">
            <Code className="size-3.5" aria-hidden /> Source
          </a>
        </footer>
      </div>
    </div>
  );
}
