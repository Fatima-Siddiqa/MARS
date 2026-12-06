// SHARED AGENT OUTPUT FORMAT.
// DRAFT: confirm every field name and range with Fatima, then edit ONLY this file.

export type Signal = "bullish" | "bearish" | "neutral";

export type AgentId = "technical" | "sentiment" | "macro" | "fx" | "fundamentals" | "forensics";

export type Evidence = {
  title: string;
  /** News evidence has a URL. Computed or file-based evidence may not. */
  url?: string;
  /** Publisher, dataset or file, e.g. "Dawn", "SBP EasyData". */
  source?: string;
  /** ISO date string, e.g. "2026-10-02". */
  date?: string;
};

/** One tracked metric, shown as a small tile in the detail popup. */
export type Indicator = { label: string; value: string };

/** One trading day for the price charts (technical agent only). */
export type ChartPoint = {
  time: string; // "YYYY-MM-DD"
  open: number | null;
  high: number | null;
  low: number | null;
  close: number | null;
  volume: number;
  sma20: number | null;
  sma50: number | null;
  sma200: number | null;
  rsi14: number | null;
  macd_hist: number | null;
};

/** Conformal range for the 20-trading-day return vs KSE-100 (backend technical/conformal.py). */
export type Range90 = {
  coverage_target: number;
  horizon_days: number;
  low_pct: number;
  high_pct: number;
  centre_pct: number;
  vol_20d_pct: number;
  /** Share of out-of-sample outcomes that fell inside ranges built this way (this stock if available). */
  coverage_measured?: number | null;
  coverage_n?: number | null;
  coverage_scope?: "this stock" | "all stocks";
};

/** Technical agent: trained-model details (absent for rule-based fallback and mock mode). */
export type TechnicalFact = { id: string; text: string; kind: string };

export type TechnicalModel = {
  name: string;
  trained_through: string;
  calibrated_on: string;
  /** Calibrated P(AVOID/HOLD/BUY) for the next ~20 trading days vs KSE-100. */
  probabilities: { AVOID: number; HOLD: number; BUY: number };
  base_rates: { AVOID: number; HOLD: number; BUY: number };
  /** 1 - P(HOLD): the part of the model with measured out-of-sample skill. */
  p_big_move: number;
  p_big_move_typical?: number | null;
  /** 90% range for the next ~20 trading days vs KSE-100 (absent for older model files). */
  range_90?: Range90 | null;
  /** Only for the legacy "threshold" decision rule; null when the stance is the model's argmax class. */
  thresholds: { bearish_below: number; bullish_above: number } | null;
  /** "argmax": stance = the model's most likely class; "threshold": legacy calibrated-score cut-offs. */
  decision_rule?: "argmax" | "threshold";
  /** Top class probability minus the second one (per-call conviction). */
  margin?: number;
  drivers_score: TechnicalDriver[];
  drivers_move: TechnicalDriver[];
};

/** Occlusion attribution: how the output moves if this one indicator were neutral. */
export type TechnicalDriver = { feature: string; reading: string; raw: string; value: number; effect: number };

export type TechnicalReliability = {
  oos_period: string;
  n_oos: number;
  n_folds: number;
  skill_index: number;
  bal_acc: { value: number; ci: [number, number]; chance: number; beats_random: boolean };
  tail: { auc: number; ci: [number, number]; atr_only_auc: number; tail_base_rate: number };
  direction: { auc: number; ci: [number, number] };
  calls: {
    buy: { n: number; hit: number | null; base: number | null };
    avoid: { n: number; hit: number | null; base: number | null };
  };
  by_fold: { fold: string; bal_acc: number | null; tail_auc: number | null; direction_auc: number | null }[];
  conformal?: {
    target_coverage: number;
    coverage: number;
    coverage_ci: [number, number];
    mean_width_z: number;
    mean_width_z_no_model: number;
    median_width_pct: number;
  };
  verdict: {
    beats_random: boolean;
    big_move_signal_established: boolean;
    direction_signal_established: boolean;
  };
};

export type TechnicalReport = {
  /** "ollama" / "llm" = written by the LLM and verified; "template" = deterministic text. */
  source: "ollama" | "llm" | "template";
  llm_model?: string | null;
  verified: boolean;
  /** True: an LLM report can still be requested (none cached yet). */
  pending: boolean;
  cached: boolean;
  attempts: number;
  notes: string[];
  generated_at?: string;
  what_would_change?: string;
  citations?: { key_findings?: string[][]; risks?: string[][] };
  facts: TechnicalFact[];
};

/** confidence = model_reliability x data_quality (see backend scoring.model_confidence). */
export type ConfidenceParts = {
  model_reliability: number;
  data_quality: number;
  reliability_source?: string;
  /** Current KSE regime. Context only: it does not change the confidence. */
  regime?: string;
  /** Skill measured in the current regime (context; regime weighting is the synthesis agent's job). */
  regime_skill?: { value: number; n?: number; used_in_confidence: boolean } | null;
  conviction?: "strong" | "weak" | null;
  overall_skill_index?: number;
};

export type TechnicalDetail = {
  model: TechnicalModel;
  reliability?: TechnicalReliability;
  report: TechnicalReport;
  findings: string[];
  confidenceParts?: ConfidenceParts;
};

export type AgentOutput = {
  agent: AgentId;
  ticker: string;
  signal: Signal;
  /** Assumed -1 (very bearish) to +1 (very bullish). Not shown in the approved UI. */
  score: number;
  /** Assumed 0 to 1. Shown as a percentage. */
  confidence: number;
  /** "Current finding" on the card: one or two sentences. */
  summary?: string;
  /** "Analytical rationale" in the detail popup. */
  rationale?: string;
  /** "Specialist indicators tracked" in the detail popup. */
  indicators?: Indicator[];
  /** "Audited evidence" in the detail popup. */
  evidence: Evidence[];
  generated_at?: string;
  /** Technical agent: last trading day analysed (ISO date). */
  as_of?: string;
  /** Technical agent: 250-day series for the charts. */
  chart?: ChartPoint[];
  /** Technical agent: family scores (-1..+1), e.g. trend, momentum. */
  families?: Record<string, number | null>;
  risks?: string[];
  warnings?: string[];
  /** Technical agent: trained-model estimate, reliability evidence and the written report. */
  technical?: TechnicalDetail;
  /** 90% conformal range shown under the confidence bar (technical and FX agents). */
  range90?: {
    label: string;
    low_pct: number;
    high_pct: number;
    coverage_measured?: number | null;
    /** Back-tested cases behind coverage_measured, and whether they are this stock's own. */
    coverage_n?: number | null;
    coverage_scope?: "this stock" | "all stocks";
  };
  /** Fundamentals agent: BUY / HOLD / AVOID, or NO CALL when no valuation is possible. */
  call?: "BUY" | "HOLD" | "AVOID" | "NO CALL";
  /** Forensics agent: flags, literature models and trained-model results. */
  forensics?: ForensicsDetail;
  /** Macro agent: how often past calls like this one were right, compared with guessing. */
  trackRecord?: MacroTrackRecord | null;
};

export type MacroTrackRecord = {
  regime: string;
  direction: "up" | "down";
  horizon_days: number;
  n_days: number;
  /** Non-overlapping 20-day windows behind the hit rate. */
  n_independent: number;
  hit_rate: number | null;
  /** Share of all days in this regime on which the market moved this way (always calling it). */
  guess_rate: number | null;
  /** (hit - guess) / (1 - guess), floored at 0: 0 = no better than guessing. Null if too few cases. */
  skill: number | null;
  hit_rate_90: [number, number] | null;
};

export type ForensicsDetail = {
  companyType: "bank" | "non-bank";
  /** Severity-weighted flag sum F, 0 to 1. */
  severity: number;
  ruleSeverity: number;
  flags: { code: string; label: string; severity: number; detail: string; critical: boolean; kind: "rule" | "model" | "text" }[];
  gates: { critical_flag: boolean; altman_distress: boolean };
  /** null for banks. */
  beneishParts: { key: string; label: string; value: number | null; effect: number | null }[] | null;
  mScore: number | null;
  z2: number | null;
  models: {
    vintage?: string;
    n_train?: number;
    n_companies?: number;
    anomaly_percentile?: number;
    anomaly_adopted?: boolean;
    anomaly_drivers?: { feature: string; z: number; effect: number }[];
    manipulation_percentile?: number;
    manipulation_adopted?: boolean;
    /** Model trained on real US fraud cases (Bao et al. 2020). */
    real_percentile?: number;
    real_adopted?: boolean;
    real_test_auc?: number;
    real_drivers?: { feature: string; z: number; effect: number }[];
  } | null;
  fiscalQuarter: string;
  period: string;
  publicFrom: string;
  history: { period: string; F_rule: number; m_score: number | null; z2: number | null }[];
};

export type AgentState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "success"; data: AgentOutput }
  | { status: "unavailable" }; // agent not built yet
