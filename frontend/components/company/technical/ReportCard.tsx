import { Bot, FileText, Loader2, RefreshCw } from "lucide-react";
import type { AgentOutput } from "@/lib/types";

// LLM-written reports are FYP-2 work. A deployment without an LLM sets NEXT_PUBLIC_LLM_REPORTS=false
// to hide the LLM badge, button and notes; the template report is shown on its own.
const LLM_REPORTS = process.env.NEXT_PUBLIC_LLM_REPORTS !== "false";

const card = "rounded-2xl border border-slate-200 bg-white p-6 shadow-sm";

export type ReportPhase = "idle" | "generating";

function Chips({ ids, facts }: { ids?: string[]; facts: Record<string, string> }) {
  if (!ids || ids.length === 0) return null;
  return (
    <span className="ml-1.5 inline-flex flex-wrap gap-1 align-middle">
      {ids.map((id) => (
        <span
          key={id}
          title={facts[id] ?? id}
          className="cursor-help rounded border border-slate-200 bg-slate-50 px-1 text-[10px] font-semibold text-slate-500"
        >
          {id}
        </span>
      ))}
    </span>
  );
}

export default function ReportCard({
  data,
  phase,
  onRegenerate,
  note,
}: {
  data: AgentOutput;
  phase: ReportPhase;
  onRegenerate: () => void;
  note?: string | null;
}) {
  const t = data.technical;
  if (!t) return null;
  const r = t.report;
  const byLLM = r.source !== "template";
  const facts = Object.fromEntries(r.facts.map((f) => [f.id, f.text]));
  const cit = r.citations ?? {};

  return (
    <div className={card}>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xs font-bold uppercase tracking-wide text-slate-800">Analyst report</h2>
        {LLM_REPORTS && (
        <div className="flex items-center gap-2">
          {byLLM ? (
            <span className="flex items-center gap-1 rounded-md border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-semibold text-indigo-700">
              <Bot className="h-3.5 w-3.5" /> Local LLM{r.llm_model ? ` · ${r.llm_model}` : ""} · numbers verified
            </span>
          ) : (
            <span className="flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-semibold text-slate-600">
              <FileText className="h-3.5 w-3.5" /> Template text (no LLM)
            </span>
          )}
          <button
            onClick={onRegenerate}
            disabled={phase === "generating"}
            className="flex items-center gap-1 rounded-lg border border-slate-200 px-2 py-1 text-[11px] font-semibold text-slate-600 hover:bg-slate-50 disabled:opacity-50"
            title="Ask the local LLM to write the report again"
          >
            <RefreshCw className={`h-3 w-3 ${phase === "generating" ? "animate-spin" : ""}`} /> {byLLM ? "Regenerate" : "Write with LLM"}
          </button>
        </div>
        )}
      </div>

      {phase === "generating" && (
        <div role="status" className="mt-3 flex items-center gap-2 rounded-lg bg-indigo-50 p-2.5 text-xs text-indigo-800">
          <Loader2 className="h-4 w-4 animate-spin" /> Writing the report with the local LLM. The numbers above are final; this can take a minute on a laptop.
        </div>
      )}

      {data.summary && <p className="mt-3 text-sm leading-relaxed text-slate-700">{data.summary}</p>}

      {t.findings.length > 0 && (
        <>
          <h3 className="mb-1 mt-4 text-[11px] font-semibold uppercase tracking-wide text-slate-400">Key findings</h3>
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-600">
            {t.findings.map((f, i) => (
              <li key={`f${i}`}>
                {f}
                <Chips ids={cit.key_findings?.[i]} facts={facts} />
              </li>
            ))}
          </ul>
        </>
      )}

      {data.risks && data.risks.length > 0 && (
        <>
          <h3 className="mb-1 mt-4 text-[11px] font-semibold uppercase tracking-wide text-slate-400">Risks and limits</h3>
          <ul className="list-disc space-y-1 pl-5 text-sm text-slate-600">
            {data.risks.map((x, i) => (
              <li key={`r${i}`}>
                {x}
                <Chips ids={cit.risks?.[i]} facts={facts} />
              </li>
            ))}
          </ul>
        </>
      )}

      {r.what_would_change && (
        <p className="mt-4 rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
          <b>What would change this view:</b> {r.what_would_change}
        </p>
      )}

      {LLM_REPORTS && (note || (!byLLM && !r.pending && r.notes.length > 0)) && (
        <p className="mt-3 text-xs text-amber-700">{note ?? r.notes[r.notes.length - 1]}</p>
      )}

      <details className="mt-4 text-xs text-slate-500">
        <summary className="cursor-pointer font-semibold text-slate-600">Evidence behind this report ({data.evidence.length})</summary>
        <ul className="mt-2 space-y-1.5">
          {data.evidence.map((e) => (
            <li key={e.title}>
              {e.title} <span className="text-slate-400">· {e.source}</span>
            </li>
          ))}
        </ul>
        <p className="mt-2 text-slate-400">
          Hover the grey tags above to read the exact fact each statement is based on.
          {LLM_REPORTS && " The LLM only phrases these facts; it never sees raw prices."}
        </p>
      </details>
    </div>
  );
}
