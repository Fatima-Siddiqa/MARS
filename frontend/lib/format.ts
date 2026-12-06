import type { AgentOutput, Signal } from "./types";

// The approved UI says Positive / Neutral / Negative.
export const SIGNAL_LABEL: Record<Signal, string> = {
  bullish: "Positive",
  neutral: "Neutral",
  bearish: "Negative",
};

export const SIGNAL_BADGE: Record<Signal, string> = {
  bullish: "border-emerald-200 bg-emerald-50 text-emerald-800",
  neutral: "border-amber-200 bg-amber-50 text-amber-800",
  bearish: "border-rose-200 bg-rose-50 text-rose-800",
};

export function confidenceBar(c: number): string {
  if (c >= 0.7) return "bg-emerald-500";
  if (c >= 0.4) return "bg-amber-500";
  return "bg-rose-500";
}

export const pct = (n: number) => `${Math.round(n * 100)}%`;

/** The headline number on an agent's bar.
 * Agents with a conformal 90% range (technical, FX) show how often that range contained the real
 * 20-day result in out-of-sample back-tests (a measured, honest high number). Their track record
 * vs guessing (`confidence`, which the synthesis agent uses as a weight) is shown as secondary text. */
export function headline(d: AgentOutput): { label: string; value: number; hint?: string; trackRecord?: number } {
  if (d.range90?.coverage_measured != null) {
    return {
      label: "Range accuracy",
      value: d.range90.coverage_measured,
      hint:
        `Share of back-tested cases where the real 20-day result vs KSE-100 fell inside the stated 90% range` +
        (d.range90.coverage_n
          ? ` (${d.range90.coverage_scope === "this stock" ? `${d.ticker} only` : "all stocks"}, ${d.range90.coverage_n.toLocaleString()} cases).`
          : "."),
      trackRecord: d.confidence,
    };
  }
  // Macro's confidence = coverage x freshness x pillar agreement: how solid today's inputs are, not
  // the chance the call is right (it did not track accuracy in the 2015-2025 walk-forward).
  // Its track record is measured separately: past calls in the same market regime and direction,
  // against always calling that direction (skill 0 = no better than guessing).
  if (d.agent === "macro") {
    const tr = d.trackRecord;
    const past =
      tr?.hit_rate != null && tr.guess_rate != null
        ? ` Past ${tr.direction} calls in a ${tr.regime.replace("_", " ")} market were right ${pct(tr.hit_rate)} of the time over ${tr.horizon_days} trading days, vs ${pct(tr.guess_rate)} for always calling ${tr.direction} (${tr.n_independent} independent periods).`
        : "";
    return {
      label: "Data reliability",
      value: d.confidence,
      hint: "How complete, recent and consistent the economic data are (coverage x freshness x agreement between the five pillars). Not the chance that the call is right." + past,
      trackRecord: tr?.skill ?? undefined,
    };
  }
  return { label: d.agent === "sentiment" || d.agent === "forensics" ? "Data quality" : "Confidence", value: d.confidence };
}
