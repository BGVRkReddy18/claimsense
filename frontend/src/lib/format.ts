import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;

export const usd = (v: number, compact = false) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    notation: compact ? "compact" : "standard",
    maximumFractionDigits: compact ? 1 : 0,
  }).format(v);

export const num = (v: number) => new Intl.NumberFormat("en-US").format(v);

export const monthLabel = (m: string) => {
  const [y, mo] = m.split("-").map(Number);
  return new Date(y, mo - 1, 1).toLocaleString("en-US", { month: "short", year: "2-digit" });
};

export const PAYER_NAMES: Record<string, string> = {
  PY01: "Medicare",
  PY02: "State Medicaid",
  PY03: "Commercial PPO",
  PY04: "Commercial HMO",
};
