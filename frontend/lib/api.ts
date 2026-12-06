import { mockOutput } from "@/data/mock";
import { adaptForensics, type BackendForensics } from "./forensics-adapter";
import { adaptTechnical, type BackendTechnical } from "./technical-adapter";
import type { AgentId, AgentOutput, Indicator, MacroTrackRecord, Signal } from "./types";

const USE_MOCK = process.env.NEXT_PUBLIC_USE_MOCK === "true";
const LIVE_SENTIMENT = process.env.NEXT_PUBLIC_LIVE_SENTIMENT !== "false";
// The forensics agent is wired to the real backend. Set NEXT_PUBLIC_USE_MOCK_FORENSICS=true to mock it.
const FORENSICS_MOCK = process.env.NEXT_PUBLIC_USE_MOCK_FORENSICS === "true";
const API_BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    const id = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(id);
      reject(new DOMException("Aborted", "AbortError"));
    }, { once: true });
  });

// The technical agent is wired to the real backend. Set NEXT_PUBLIC_USE_MOCK_TECHNICAL=true to mock it.
const TECH_MOCK = process.env.NEXT_PUBLIC_USE_MOCK_TECHNICAL === "true";
// Raw price files end in mid-2026; set e.g. 2026-07-14 to analyse as of a past date (optional).
const TECH_AS_OF = process.env.NEXT_PUBLIC_TECH_AS_OF;

/**
 * report: omitted/"auto" = backend answers at once (cached LLM report if it exists, else template text);
 * "llm" = wait for the local LLM to write the report; "refresh" = regenerate it, ignoring the cache.
 */
async function fetchTechnical(
  ticker: string,
  signal?: AbortSignal,
  report?: "auto" | "llm" | "refresh",
): Promise<AgentOutput> {
  const params = new URLSearchParams();
  if (TECH_AS_OF) params.set("as_of", TECH_AS_OF);
  if (report) params.set("report", report);
  const q = params.size ? `?${params.toString()}` : "";
  const res = await fetch(`${API_BASE}/agents/technical/${encodeURIComponent(ticker)}${q}`, { signal });
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  const body = (await res.json()) as BackendTechnical;
  if (body.status === "unavailable" || body.status === "error") {
    throw new Error(body.warnings?.[0] ?? `Technical agent ${body.status}`);
  }
  return adaptTechnical(body);
}

async function fetchForensics(ticker: string, signal?: AbortSignal): Promise<AgentOutput> {
  const res = await fetch(`${API_BASE}/agents/forensics/${encodeURIComponent(ticker)}`, { signal });
  if (!res.ok) throw new Error(`Request failed (${res.status})`);
  const body = (await res.json()) as BackendForensics;
  if (body.status === "unavailable" || body.status === "error") {
    throw new Error(body.warnings?.[0] ?? `Forensics agent ${body.status}`);
  }
  return adaptForensics(body);
}

/** Technical company page: ask the local LLM to write (or re-write) the report. Can take a minute. */
export function fetchTechnicalReport(ticker: string, signal?: AbortSignal, refresh = false): Promise<AgentOutput> {
  return fetchTechnical(ticker, signal, refresh ? "refresh" : "llm");
}

type BackendEvidence = {
  claim: string;
  source_name: string;
  source_url?: string | null;
  source_type?: string | null;
  excerpt?: string | null;
};

type BackendAgentOutput = {
  agent: string;
  ticker: string;
  as_of: string;
  status: "ok" | "degraded" | "unavailable" | "error";
  stance: Signal;
  score: number;
  confidence: number;
  summary?: string;
  key_findings?: string[];
  risks?: string[];
  evidence?: BackendEvidence[];
  metrics?: Record<string, unknown>;
  warnings?: string[];
};

function toIndicators(raw: BackendAgentOutput): Indicator[] {
  const m = raw.metrics ?? {};
  const items: Array<[string, unknown]> = [
    ["Score", raw.score.toFixed(4)],
    ["Confidence", `${Math.round(raw.confidence * 100)}%`],
    ["Articles in window", m.articles_in_window],
    ["Effective articles", m.effective_articles],
    ["Window", typeof m.window_days === "number" ? `${m.window_days} days` : undefined],
    ["Model", m.model_version],
    ["Scored by", Array.isArray(m.scored_with) ? m.scored_with.join(", ").replace("ProsusAI/finbert+lora@T=1.0", "FinBERT + LoRA (fine-tuned, ft1)") : undefined],
    ["Parent", m.parent],
  ];
  return items
    .filter(([, value]) => value !== undefined && value !== null && value !== "")
    .map(([label, value]) => ({ label, value: String(value) }));
}

function adaptSentiment(raw: BackendAgentOutput): AgentOutput {
  if (raw.status !== "ok" && raw.status !== "degraded") {
    throw new Error((raw.warnings ?? []).join("; ") || `Sentiment agent status: ${raw.status}`);
  }
  return {
    agent: "sentiment",
    ticker: raw.ticker,
    signal: raw.stance,
    score: raw.score,
    // FinBERT (LoRA fine-tuned) model confidence, shown as "Confidence" like the other agents.
    confidence: raw.confidence,
    summary: raw.summary ?? "No sentiment summary returned.",
    rationale: (raw.key_findings ?? []).join(" ") || raw.summary || "No additional rationale returned.",
    indicators: toIndicators(raw),
    evidence: (raw.evidence ?? []).map((ev) => ({
      title: ev.claim,
      source: ev.source_name,
      ...(ev.source_url ? { url: ev.source_url } : {}),
    })),
    generated_at: raw.as_of,
  };
}

// The FX Impact agent is wired to the real backend. Set NEXT_PUBLIC_USE_MOCK_FX=true to mock it.
const FX_MOCK = process.env.NEXT_PUBLIC_USE_MOCK_FX === "true";

function adaptFx(raw: BackendAgentOutput): AgentOutput {
  if (raw.status !== "ok" && raw.status !== "degraded") {
    throw new Error((raw.warnings ?? []).join("; ") || `FX agent status: ${raw.status}`);
  }
  const m = raw.metrics ?? {};
  const indicators = Array.isArray(m.indicators) ? (m.indicators as Indicator[]) : [];
  // 90% conformal range IF the rupee weakens 5% over the next 20 trading days (backend scoring.scenario_ranges)
  const r9 = m.range_90 as
    | {
        coverage_target: number;
        coverage_measured?: number | null;
        coverage_n?: number | null;
        coverage_scope?: "this stock" | "all stocks";
        scenarios: { pkr_move_pct: number; low_pct: number; high_pct: number }[] }
    | null
    | undefined;
  const weak5 = r9?.scenarios.find((s) => s.pkr_move_pct === 5);
  return {
    agent: "fx",
    range90:
      r9 && weak5
        ? {
            label: `${Math.round(r9.coverage_target * 100)}% range, 20 days vs KSE-100, if PKR weakens 5%`,
            low_pct: weak5.low_pct,
            high_pct: weak5.high_pct,
            coverage_measured: r9.coverage_measured,
            coverage_n: r9.coverage_n,
            coverage_scope: r9.coverage_scope,
          }
        : undefined,
    ticker: raw.ticker,
    signal: raw.stance,
    score: raw.score,
    // Measured out-of-sample reliability x exposure certainty x data quality (see docs/fx_agent.md).
    confidence: raw.confidence,
    summary: raw.summary ?? "No FX summary returned.",
    rationale: [...(raw.key_findings ?? []), ...(raw.risks ?? []).map((r) => `Risk: ${r}`)].join(" ") || raw.summary,
    indicators,
    evidence: (raw.evidence ?? []).map((ev) => ({
      title: ev.claim,
      source: ev.source_name,
      ...(ev.source_url ? { url: ev.source_url } : {}),
    })),
    generated_at: raw.as_of,
  };
}

async function fetchFx(ticker: string, signal?: AbortSignal): Promise<AgentOutput> {
  const q = TECH_AS_OF ? `?as_of=${encodeURIComponent(TECH_AS_OF)}` : "";
  const res = await fetch(`${API_BASE}/agents/fx/${encodeURIComponent(ticker)}${q}`, { signal });
  if (!res.ok) throw new Error(`FX API request failed (${res.status})`);
  return adaptFx((await res.json()) as BackendAgentOutput);
}

// Shape the backend actually returns (the team's agent contract). Used by the macro agent.
type BackendOutput = {
  agent: AgentId;
  ticker: string;
  as_of?: string;
  status?: "ok" | "degraded" | "unavailable" | "error";
  stance: Signal;
  score: number;
  confidence: number;
  summary?: string;
  key_findings?: string[];
  risks?: string[];
  evidence?: {
    claim: string;
    source_name?: string;
    source_url?: string | null;
    retrieved_at?: string;
  }[];
  metrics?: { indicators?: { label: string; value: string }[]; track_record?: MacroTrackRecord | null };
  warnings?: string[];
};

function toAgentOutput(raw: BackendOutput): AgentOutput {
  const rationale = [
    ...(raw.key_findings ?? []),
    ...(raw.risks ?? []).map((r) => `Risk: ${r}`),
  ].join("\n");
  return {
    agent: raw.agent,
    ticker: raw.ticker,
    signal: raw.stance,
    score: raw.score,
    confidence: raw.confidence,
    summary: raw.summary,
    rationale: rationale || undefined,
    indicators: raw.metrics?.indicators,
    trackRecord: raw.metrics?.track_record ?? null,
    evidence: (raw.evidence ?? []).map((e) => ({
      title: e.claim,
      ...(e.source_url ? { url: e.source_url } : {}),
      source: e.source_name,
      date: e.retrieved_at?.slice(0, 10),
    })),
    generated_at: raw.as_of,
  };
}

// The macro agent is wired to the real backend (which calls Mariam's macro service on :8010).
// Set NEXT_PUBLIC_USE_MOCK_MACRO=true to mock it.
const MACRO_MOCK = process.env.NEXT_PUBLIC_USE_MOCK_MACRO === "true";

async function fetchMacro(ticker: string, signal?: AbortSignal): Promise<AgentOutput> {
  const res = await fetch(`${API_BASE}/agents/macro/${encodeURIComponent(ticker)}`, { signal });
  if (!res.ok) throw new Error(`Macro API request failed (${res.status})`);
  const body = (await res.json()) as BackendOutput;
  if (body.status === "unavailable" || body.status === "error") {
    throw new Error(body.warnings?.[0] ?? `Macro agent ${body.status}`);
  }
  return toAgentOutput(body);
}

const fmtPct = (v: unknown) => (typeof v === "number" ? `${(v * 100).toFixed(1)}%` : undefined);
const fmtRs = (v: unknown) => (typeof v === "number" ? `Rs ${v.toFixed(2)}` : undefined);
const fmtX = (v: unknown) => (typeof v === "number" ? `${v.toFixed(2)}x` : undefined);

// Fundamentals agent (official PSX data + trained valuation model). The BUY / HOLD / AVOID call
// is in metrics.call; stance carries the same decision.
function adaptFundamentals(raw: BackendAgentOutput): AgentOutput {
  if (raw.status !== "ok" && raw.status !== "degraded") {
    throw new Error((raw.warnings ?? []).join("; ") || raw.summary || `Fundamentals agent status: ${raw.status}`);
  }
  const m = (raw.metrics ?? {}) as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  const ratio = (name: string) => (m.ratios ?? []).find((r: { name: string }) => r.name === name);
  const v = m.valuation ?? {};
  const items: Array<[string, string | undefined]> = [
    ["Call", m.call],
    ["Fair value / share", fmtRs(v.implied_value_per_share ?? m.peer_baseline?.implied_value_per_share)],
    ["Price", fmtRs(m.market?.price)],
    ["Valuation gap", fmtPct(m.gap)],
    ["P/E (TTM)", fmtX(ratio("pe")?.value)],
    ["P/B", fmtX(ratio("pb")?.value)],
    ["ROE", fmtPct(ratio("roe")?.value)],
    ["Peers", m.peers ? `${m.peers.peers.length} (${m.peers.strength})` : undefined],
    ["Valued by", m.gap_source],
  ];
  return {
    agent: "fundamentals",
    ticker: raw.ticker,
    signal: raw.stance,
    call: m.call,
    score: raw.score,
    confidence: raw.confidence,
    summary: raw.summary,
    rationale: (raw.key_findings ?? []).join("\n") || raw.summary,
    indicators: items.filter(([, val]) => val !== undefined).map(([label, value]) => ({ label, value: value as string })),
    evidence: (raw.evidence ?? []).map((ev) => ({
      title: ev.claim,
      source: ev.source_name,
      ...(ev.source_url ? { url: ev.source_url } : {}),
    })),
    generated_at: raw.as_of,
    risks: raw.risks,
    warnings: raw.warnings,
  };
}

export async function fetchFundamentals(ticker: string, signal?: AbortSignal): Promise<AgentOutput> {
  const res = await fetch(`${API_BASE}/agents/fundamentals/${encodeURIComponent(ticker)}`, { signal });
  if (!res.ok) throw new Error(`Fundamentals API request failed (${res.status})`);
  return adaptFundamentals((await res.json()) as BackendAgentOutput);
}

export async function fetchAgent(agent: AgentId, ticker: string, signal?: AbortSignal): Promise<AgentOutput> {
  // The technical agent is wired to the real backend.
  if (agent === "technical" && !TECH_MOCK) return fetchTechnical(ticker, signal);
  if (agent === "forensics" && !FORENSICS_MOCK) return fetchForensics(ticker, signal);
  if (agent === "fx" && !FX_MOCK) return fetchFx(ticker, signal);
  if (agent === "macro" && !MACRO_MOCK) return fetchMacro(ticker, signal);
  if (agent === "fundamentals" && !USE_MOCK) return fetchFundamentals(ticker, signal);
  // The sentiment agent is live; other specialist agents remain on demo data until implemented.
  if (USE_MOCK || agent !== "sentiment" || !LIVE_SENTIMENT) {
    await sleep(800 + Math.random() * 1400, signal);
    return mockOutput(agent, ticker);
  }

  const res = await fetch(`${API_BASE}/agents/sentiment/${encodeURIComponent(ticker)}`, { signal });
  if (!res.ok) {
    const detail = await res.text().catch(() => "");
    throw new Error(`Sentiment API request failed (${res.status})${detail ? `: ${detail}` : ""}`);
  }
  return adaptSentiment((await res.json()) as BackendAgentOutput);
}
