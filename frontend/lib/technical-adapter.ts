import type {
  AgentOutput,
  ChartPoint,
  ConfidenceParts,
  Evidence,
  Indicator,
  Signal,
  TechnicalModel,
  TechnicalReliability,
  TechnicalReport,
} from "./types";

// Shape returned by GET /agents/technical/{ticker} (backend AgentOutput + metrics).
export type BackendTechnical = {
  ticker: string;
  as_of?: string | null;
  status: "ok" | "degraded" | "unavailable" | "error";
  stance: Signal;
  score: number;
  confidence: number;
  summary?: string;
  key_findings?: string[];
  risks?: string[];
  warnings?: string[];
  evidence?: { claim: string; source_name: string; source_url?: string | null; excerpt?: string; retrieved_at?: string }[];
  metrics?: {
    indicators?: Record<string, number | null>;
    families?: Record<string, number | null>;
    chart?: ChartPoint[];
    // Added with the trained model + LLM report (absent when the backend used the rule fallback).
    model?: TechnicalModel;
    reliability?: TechnicalReliability | null;
    report?: TechnicalReport;
    confidence_parts?: ConfidenceParts;
  };
};

const num = (v: number | null | undefined, d = 1) => (v == null ? "n/a" : v.toFixed(d));
const pctv = (v: number | null | undefined) => (v == null ? "n/a" : `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`);

function rsiZone(r: number | null | undefined): string {
  if (r == null) return "n/a";
  return r > 70 ? "Overbought" : r < 30 ? "Oversold" : "Neutral";
}

const sgn = (x: number) => (x > 0 ? `+${x.toFixed(1)}` : x.toFixed(1));

export function adaptTechnical(b: BackendTechnical): AgentOutput {
  const ind = b.metrics?.indicators ?? {};
  const indicators: Indicator[] = [
    { label: "RSI (14)", value: `${num(ind.rsi14)} (${rsiZone(ind.rsi14)})` },
    { label: "MACD histogram", value: `${num(ind.macd_hist, 2)} (${(ind.macd_hist ?? 0) >= 0 ? "Bullish" : "Bearish"})` },
    { label: "ADX (14)", value: `${num(ind.adx14)} (${(ind.adx14 ?? 0) >= 20 ? "Trending" : "Sideways"})` },
    { label: "SMA 50", value: `PKR ${num(ind.sma50, 2)}` },
    { label: "6-month return", value: pctv(ind.ret_6m) },
    { label: "3M vs KSE-100", value: pctv(ind.rs_3m) },
  ];

  const m = b.metrics?.model;
  if (m) {
    const p = m.probabilities;
    indicators.unshift({
      label: "Model estimate (20d vs KSE-100)",
      value: `Beat ${Math.round(p.BUY * 100)}% · In line ${Math.round(p.HOLD * 100)}% · Lag ${Math.round(p.AVOID * 100)}%`,
    });
    const r9 = m.range_90;
    if (r9) {
      indicators.splice(1, 0, {
        label: `${Math.round(r9.coverage_target * 100)}% range (20d vs KSE-100)`,
        value: `${sgn(r9.low_pct)}% to ${sgn(r9.high_pct)}%`,
      });
    }
  }

  const evidence: Evidence[] = (b.evidence ?? []).map((e) => ({
    title: e.claim.charAt(0).toUpperCase() + e.claim.slice(1),
    url: e.source_url ?? undefined,
    source: [e.source_name, e.excerpt].filter(Boolean).join(" · "),
    date: b.as_of?.slice(0, 10),
  }));

  const sentences = (b.summary ?? "").split(/(?<=\.)\s+/);
  const rationale = [
    ...(b.key_findings ?? []),
    ...(b.risks?.length ? [`Risks: ${b.risks.join(" ")}`] : []),
  ].join(" ");

  return {
    agent: "technical",
    ticker: b.ticker,
    signal: b.stance,
    score: b.score,
    confidence: b.confidence,
    summary: sentences.slice(0, 2).join(" ") || undefined,
    rationale: rationale || undefined,
    indicators,
    evidence,
    as_of: b.as_of?.slice(0, 10),
    chart: b.metrics?.chart,
    families: b.metrics?.families,
    risks: b.risks,
    warnings: b.warnings,
    range90: m?.range_90
      ? {
          label: `${Math.round(m.range_90.coverage_target * 100)}% range, next 20 days vs KSE-100`,
          low_pct: m.range_90.low_pct,
          high_pct: m.range_90.high_pct,
          coverage_measured: m.range_90.coverage_measured,
          coverage_n: m.range_90.coverage_n,
          coverage_scope: m.range_90.coverage_scope,
        }
      : undefined,
    technical:
      m && b.metrics?.report
        ? {
            model: m,
            reliability: b.metrics.reliability ?? undefined,
            report: b.metrics.report,
            findings: b.key_findings ?? [],
            confidenceParts: b.metrics.confidence_parts,
          }
        : undefined,
  };
}
