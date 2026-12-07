"use client";

import { ArrowUp, BookOpen, ExternalLink, Sparkles } from "lucide-react";
import { useSearchParams } from "next/navigation";
import { Fragment, Suspense, useEffect, useRef, useState, type ReactNode } from "react";
import { Card, PageHeader, Pill } from "@/components/ui";
import { postJSON, type AskResponse, type Citation } from "@/lib/api";
import { cn } from "@/lib/format";

const SUGGESTIONS = [
  "Why are physical therapy claims for Commercial HMO members being denied since October 2025?",
  "How long does a provider have to file a Medicare claim?",
  "What does denial code CO-197 mean and how do I fix it?",
  "What is the deadline to request a redetermination?",
  "When should the KX modifier be used on therapy claims?",
  "What counts as an exact duplicate claim?",
];

type Turn = { id: number; question: string; response?: AskResponse; error?: string };

function withCitations(text: string, citations: Citation[], turnId: number): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    if (!m) return <Fragment key={i}>{part}</Fragment>;
    const c = citations.find((x) => x.n === Number(m[1]));
    if (!c) return <Fragment key={i}>{part}</Fragment>;
    return (
      <a
        key={i}
        href={`#src-${turnId}-${c.n}`}
        title={`${c.doc_title} §${c.section}`}
        className="mx-0.5 inline-flex h-4.5 min-w-4.5 -translate-y-px items-center justify-center rounded bg-accent-soft px-1 align-middle text-[10px] font-semibold text-accent hover:bg-accent hover:text-accent-ink"
      >
        {c.n}
      </a>
    );
  });
}

function Sources({ citations, turnId }: { citations: Citation[]; turnId: number }) {
  return (
    <div className="mt-4 grid gap-2 sm:grid-cols-2">
      {citations.map((c) => (
        <a
          id={`src-${turnId}-${c.n}`}
          key={c.n}
          href={c.source.startsWith("http") ? `${c.source}${c.page ? `#page=${c.page}` : ""}` : undefined}
          target="_blank"
          rel="noreferrer"
          className={cn(
            "group block rounded-lg border p-3 text-xs transition-colors",
            c.cited ? "border-accent/40 bg-accent-soft/40" : "border-line opacity-70 hover:opacity-100",
          )}
        >
          <div className="flex items-start gap-2">
            <span className={cn("grid size-4.5 shrink-0 place-items-center rounded text-[10px] font-semibold",
              c.cited ? "bg-accent text-accent-ink" : "bg-surface-2 text-ink-2")}>{c.n}</span>
            <div className="min-w-0">
              <p className="truncate font-medium text-ink">§{c.section} {c.section_title}</p>
              <p className="mt-0.5 truncate text-ink-3">{c.doc_title}{c.page ? ` · p. ${c.page}` : ""}</p>
            </div>
            {c.source.startsWith("http") && <ExternalLink className="ml-auto size-3.5 shrink-0 text-ink-3 group-hover:text-ink" aria-hidden />}
          </div>
          <p className="mt-2 line-clamp-3 text-ink-2">{c.snippet}</p>
        </a>
      ))}
    </div>
  );
}

function Assistant() {
  const params = useSearchParams();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const bottom = useRef<HTMLDivElement>(null);
  const asked = useRef(false);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || busy) return;
    const id = Date.now();
    setTurns((t) => [...t, { id, question: q }]);
    setInput("");
    setBusy(true);
    try {
      const response = await postJSON<AskResponse>("/v1/assistant/ask", { question: q, k: 4 });
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, response } : x)));
    } catch (e) {
      setTurns((t) => t.map((x) => (x.id === id ? { ...x, error: (e as Error).message } : x)));
    } finally {
      setBusy(false);
    }
  }

  useEffect(() => {
    const q = params.get("q");
    if (q && !asked.current) {
      asked.current = true;
      ask(q);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [params]);

  useEffect(() => {
    // Braces matter: newer browsers return a Promise from scrollIntoView, which React would treat as a cleanup.
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [turns]);

  return (
    <div className="flex min-h-[calc(100vh-11rem)] flex-col">
      <PageHeader
        title="Billing assistant"
        description="Answers come only from the knowledge base (CMS Medicare manuals, payer policies, denial codes) and every claim is cited. Retrieval: BM25 + vector search, fused and reranked."
      />

      <div className="flex-1 space-y-6">
        {turns.length === 0 && (
          <Card className="p-6">
            <div className="flex items-center gap-2 text-sm font-medium text-ink">
              <BookOpen className="size-4 text-accent" aria-hidden /> Try a question
            </div>
            <div className="mt-3 grid gap-2 sm:grid-cols-2">
              {SUGGESTIONS.map((s) => (
                <button key={s} onClick={() => ask(s)}
                  className="rounded-lg border border-line px-3 py-2.5 text-left text-sm text-ink-2 transition-colors hover:border-accent/40 hover:bg-accent-soft/40 hover:text-ink">
                  {s}
                </button>
              ))}
            </div>
          </Card>
        )}

        {turns.map((t) => (
          <div key={t.id} className="space-y-3">
            <div className="flex justify-end">
              <p className="max-w-2xl rounded-2xl rounded-br-md bg-accent px-4 py-2.5 text-sm text-accent-ink">{t.question}</p>
            </div>
            <Card className="max-w-4xl p-5">
              <div className="mb-2 flex items-center gap-2 text-xs text-ink-2">
                <Sparkles className="size-3.5 text-accent" aria-hidden /> ClaimSense
                {t.response && (
                  <span className="ml-auto flex items-center gap-2">
                    <Pill>{t.response.backend}</Pill>
                    <span className="tabular">retrieval {t.response.retrieval_ms.toFixed(0)} ms · generation {t.response.generation_ms.toFixed(0)} ms</span>
                  </span>
                )}
              </div>
              {t.error ? (
                <p className="text-sm text-critical-ink">{t.error}</p>
              ) : t.response ? (
                <>
                  <p className="text-[15px] leading-relaxed text-ink">{withCitations(t.response.answer, t.response.citations, t.id)}</p>
                  <Sources citations={t.response.citations} turnId={t.id} />
                </>
              ) : (
                <div className="space-y-2">
                  <p className="typing flex gap-1 text-ink-3" aria-label="Searching the knowledge base">
                    <span>●</span><span>●</span><span>●</span>
                  </p>
                  <p className="text-xs text-ink-3">Searching 1,577 passages and reranking the best matches…</p>
                </div>
              )}
            </Card>
          </div>
        ))}
        <div ref={bottom} />
      </div>

      <form
        onSubmit={(e) => { e.preventDefault(); ask(input); }}
        className="sticky bottom-4 mt-6 flex items-center gap-2 rounded-2xl border border-line bg-surface p-2 shadow-lg"
      >
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about filing limits, denial codes, appeals, modifiers…"
          aria-label="Question"
          className="flex-1 bg-transparent px-3 py-2 text-sm text-ink outline-none placeholder:text-ink-3"
          maxLength={500}
        />
        <button type="submit" disabled={busy || input.trim().length < 3} aria-label="Ask"
          className="grid size-9 place-items-center rounded-xl bg-accent text-accent-ink transition-opacity disabled:opacity-40">
          <ArrowUp className="size-4" />
        </button>
      </form>
    </div>
  );
}

export default function AssistantPage() {
  return (
    <Suspense>
      <Assistant />
    </Suspense>
  );
}
