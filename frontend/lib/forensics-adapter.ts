import type { AgentOutput, ForensicsDetail, Indicator, Signal } from "./types";

// Shape returned by GET /agents/forensics/{ticker} (backend AgentOutput + metrics).
export type BackendForensics = {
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
  evidence?: { claim: string; source_name: string; source_url?: string | null; excerpt?: string | null }[];
  metrics?: {
    company_type?: "bank" | "non-bank";
    F: number;
    F_rule: number;
    flags: ForensicsDetail["flags"];
    gates: ForensicsDetail["gates"];
    indicators?: Indicator[];
    beneish_parts: ForensicsDetail["beneishParts"];
    ratios: Record<string, number | null>;
    models?: Partial<ForensicsDetail["models"] & object>;
    period: string;
    fiscal_quarter: string;
    public_from: string;
    history: ForensicsDetail["history"];
  };
};

export function adaptForensics(b: BackendForensics): AgentOutput {
  const m = b.metrics;
  const models = m?.models;
  return {
    agent: "forensics",
    ticker: b.ticker,
    signal: b.stance,
    score: b.score,
    // For forensics this field is the data-quality index q, and the UI labels it "Data quality".
    confidence: b.confidence,
    summary: b.summary,
    rationale: (b.key_findings ?? []).join(" ") || undefined,
    indicators: m?.indicators,
    evidence: (b.evidence ?? []).map((e) => ({
      title: e.claim,
      url: e.source_url ?? undefined,
      source: [e.source_name, e.excerpt].filter(Boolean).join(" · "),
      date: m?.period,
    })),
    as_of: b.as_of?.slice(0, 10),
    risks: b.risks,
    warnings: b.warnings,
    // A text-only result (no statements on file, only the audit report) has no statement details.
    forensics: m?.company_type && {
      companyType: m.company_type,
      severity: m.F,
      ruleSeverity: m.F_rule,
      flags: m.flags,
      gates: m.gates,
      beneishParts: m.beneish_parts,
      mScore: m.ratios?.m_score ?? null,
      z2: m.ratios?.z2 ?? null,
      models: models && (models.vintage || models.real_percentile != null) ? (models as NonNullable<ForensicsDetail["models"]>) : null,
      fiscalQuarter: m.fiscal_quarter,
      period: m.period,
      publicFrom: m.public_from,
      history: m.history,
    },
  };
}
