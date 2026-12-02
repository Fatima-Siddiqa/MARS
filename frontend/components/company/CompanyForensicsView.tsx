"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, RotateCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { fetchAgent } from "@/lib/api";
import { SIGNAL_BADGE, SIGNAL_LABEL, confidenceBar, pct } from "@/lib/format";
import type { AgentOutput, ForensicsDetail } from "@/lib/types";

type State = { status: "loading" } | { status: "error"; message: string } | { status: "success"; data: AgentOutput };

const card = "rounded-2xl border border-slate-200 bg-white p-6 shadow-sm";
const heading = "mb-3 text-xs font-bold uppercase tracking-wide text-slate-800";
const signed = (n: number, d = 2) => `${n >= 0 ? "+" : ""}${n.toFixed(d)}`;

const KIND_LABEL: Record<string, string> = { rule: "Rule", model: "Trained model", text: "Audit text" };

function severityStyle(s: number) {
  if (s >= 0.25) return "border-rose-200 bg-rose-50 text-rose-800";
  if (s >= 0.15) return "border-amber-200 bg-amber-50 text-amber-800";
  return "border-slate-200 bg-slate-50 text-slate-700";
}

/** Value marker on a line split into named zones. */
function Gauge({
  label,
  value,
  min,
  max,
  zones,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  zones: { to: number; name: string; color: string }[];
}) {
  const at = (v: number) => Math.min(100, Math.max(0, ((v - min) / (max - min)) * 100));
  const zone = zones.find((z) => value <= z.to) ?? zones[zones.length - 1];
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="text-sm text-slate-600">{label}</span>
        <span className="font-mono text-lg font-bold">
          {value.toFixed(2)} <span className="font-sans text-xs font-semibold text-slate-500">{zone.name}</span>
        </span>
      </div>
      <div className="relative mt-2 flex h-2.5 overflow-hidden rounded-full" role="img" aria-label={`${label} ${value.toFixed(2)}, ${zone.name}`}>
        {zones.map((z, i) => (
          <div key={z.name} className={z.color} style={{ width: `${at(z.to) - (i === 0 ? 0 : at(zones[i - 1].to))}%` }} />
        ))}
        <div className="absolute inset-y-0 w-1 -translate-x-1/2 bg-slate-900" style={{ left: `${at(value)}%` }} />
      </div>
      <div className="mt-1 flex justify-between text-[11px] text-slate-500">
        {zones.map((z) => (
          <span key={z.name}>{z.name}</span>
        ))}
      </div>
    </div>
  );
}

function FlagList({ f }: { f: ForensicsDetail }) {
  if (f.flags.length === 0) {
    return (
      <p className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800">
        <ShieldCheck className="h-4 w-4 shrink-0" /> No check was triggered. This is only mildly positive.
      </p>
    );
  }
  return (
    <ul className="space-y-2">
      {f.flags.map((x) => (
        <li key={x.code} className={`rounded-xl border p-3 text-sm ${severityStyle(x.severity)}`}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold">
              {x.label}
              {x.critical && <span className="ml-2 rounded bg-rose-700 px-1.5 py-0.5 text-[10px] font-bold uppercase text-white">Critical</span>}
            </span>
            <span className="text-xs">
              {KIND_LABEL[x.kind] ?? x.kind} · severity <b className="font-mono">{x.severity.toFixed(2)}</b>
            </span>
          </div>
          <p className="mt-1 break-words">{x.detail}</p>
        </li>
      ))}
    </ul>
  );
}

function BeneishParts({ f }: { f: ForensicsDetail }) {
  if (!f.beneishParts) return null;
  const maxAbs = Math.max(0.2, ...f.beneishParts.map((p) => Math.abs(p.effect ?? 0)));
  return (
    <div className={card}>
      <h2 className={heading}>What moves the Beneish M-score</h2>
      <p className="mb-3 text-xs text-slate-500">Push on M compared with an unchanged company. Right raises suspicion, left lowers it.</p>
      <ul className="space-y-2.5">
        {f.beneishParts.map((p) => {
          const w = ((Math.abs(p.effect ?? 0) / maxAbs) * 50).toFixed(1);
          const up = (p.effect ?? 0) >= 0;
          return (
            <li key={p.key}>
              <div className="mb-1 flex justify-between gap-2 text-xs text-slate-600">
                <span>{p.label}</span>
                <span className="shrink-0 font-mono">{p.effect == null ? "not available" : `${p.value?.toFixed(2)} → ${signed(p.effect)}`}</span>
              </div>
              <div className="relative h-2 rounded bg-slate-100">
                <div className="absolute left-1/2 top-0 h-2 w-px bg-slate-400" />
                {p.effect != null && (
                  <div className={`absolute top-0 h-2 rounded ${up ? "bg-rose-500" : "bg-emerald-500"}`} style={{ left: up ? "50%" : `${50 - Number(w)}%`, width: `${w}%` }} />
                )}
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Models({ f }: { f: ForensicsDetail }) {
  const m = f.models;
  const rows = m
    ? [
        ...(m.real_percentile != null && !Number.isNaN(m.real_percentile)
          ? [{ name: "Fraud model (real US cases)", value: m.real_percentile, adopted: !!m.real_adopted, note: `Similarity to real fraud cases; test AUC ${m.real_test_auc?.toFixed(2) ?? "n/a"} on US data` }]
          : []),
        ...(m.anomaly_percentile != null
          ? [{ name: "Isolation Forest", value: m.anomaly_percentile, adopted: !!m.anomaly_adopted, note: "How unusual the ratios are against peers" }]
          : []),
        ...(m.manipulation_percentile != null
          ? [{ name: "Manipulation classifier", value: m.manipulation_percentile, adopted: !!m.manipulation_adopted, note: "Similarity to simulated manipulation" }]
          : []),
      ]
    : [];
  return (
    <div className={card}>
      <h2 className={heading}>Trained models</h2>
      {!m ? (
        <p className="text-sm text-slate-500">No trained model is available, so only the rules were used.</p>
      ) : (
        <>
          <ul className="space-y-4">
            {rows.map((r) => (
              <li key={r.name}>
                <div className="flex items-center justify-between gap-2 text-sm">
                  <span className="font-semibold">{r.name}</span>
                  <span className="font-mono">percentile {Math.floor(r.value * 100)}</span>
                </div>
                <div className="relative mt-1 h-2 rounded bg-slate-100">
                  <div className={`h-2 rounded ${r.value >= 0.95 ? "bg-rose-500" : "bg-blue-500"}`} style={{ width: pct(r.value) }} />
                  <div className="absolute top-0 h-2 w-px bg-slate-900" style={{ left: "95%" }} title="Flag threshold: 95th percentile" />
                </div>
                <p className="mt-1 text-xs text-slate-500">
                  {r.note}. {r.adopted ? "Counts towards the score." : "Shown for information only; it adds nothing to the score."}
                </p>
              </li>
            ))}
          </ul>
          {m.anomaly_drivers && m.anomaly_drivers.length > 0 && (
            <p className="mt-3 text-xs text-slate-500">
              Most unusual inputs: {m.anomaly_drivers.map((d) => `${d.feature} (${signed(d.z, 1)} robust z)`).join(", ")}
            </p>
          )}
          {m.vintage && (
            <p className="mt-3 border-t border-slate-100 pt-3 text-xs text-slate-500">
              Isolation Forest and manipulation classifier: trained on {m.n_train} statements of {m.n_companies} other companies, up to {m.vintage}. This company is excluded from its own models.
            </p>
          )}
          {m.real_drivers && m.real_drivers.length > 0 && (
            <p className="mt-3 text-xs text-slate-500">
              Fraud model pushed up most by: {m.real_drivers.map((d) => `${d.feature} (${signed(d.z, 1)} robust z)`).join(", ")}
            </p>
          )}
          {m.real_percentile != null && (
            <p className="mt-2 text-xs text-slate-500">
              Fraud model: trained on US companies with SEC-confirmed fraud (Bao et al., 2020); its accuracy on PSX cannot be measured.
            </p>
          )}
        </>
      )}
    </div>
  );
}

function History({ f }: { f: ForensicsDetail }) {
  const h = f.history;
  if (h.length < 2) return null;
  const W = 640, H = 160, L = 34, B = 24, T = 8;
  const x = (i: number) => L + (i * (W - L - 12)) / (h.length - 1);
  const y = (v: number) => T + (1 - v) * (H - T - B);
  return (
    <div className={card}>
      <h2 className={heading}>Rule-based red-flag severity by quarter</h2>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Red-flag severity F by quarter, 0 to 1">
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={L} x2={W - 12} y1={y(v)} y2={y(v)} stroke="#e2e8f0" />
            <text x={L - 6} y={y(v) + 4} textAnchor="end" fontSize="11" fill="#64748b">
              {v.toFixed(1)}
            </text>
          </g>
        ))}
        <polyline fill="none" stroke="#2563eb" strokeWidth="2" points={h.map((p, i) => `${x(i)},${y(p.F_rule)}`).join(" ")} />
        {h.map((p, i) => (
          <g key={p.period}>
            <circle cx={x(i)} cy={y(p.F_rule)} r="4" fill="#2563eb">
              <title>{`${p.period}: F ${p.F_rule.toFixed(2)}${p.m_score != null ? `, M ${p.m_score.toFixed(2)}` : ""}${p.z2 != null ? `, Z'' ${p.z2.toFixed(2)}` : ""}`}</title>
            </circle>
            {(i % 2 === 0 || i === h.length - 1) && (
              <text x={x(i)} y={H - 6} textAnchor={i === h.length - 1 ? "end" : "middle"} fontSize="11" fill="#64748b">
                {p.period.slice(0, 7)}
              </text>
            )}
          </g>
        ))}
      </svg>
    </div>
  );
}

// Render with key={ticker} so a new ticker restarts in the loading state.
export default function CompanyForensicsView({ ticker }: { ticker: string }) {
  const [state, setState] = useState<State>({ status: "loading" });
  const [attempt, setAttempt] = useState(0);

  const load = useCallback(
    (signal: AbortSignal) => {
      fetchAgent("forensics", ticker, signal)
        .then((data) => setState({ status: "success", data }))
        .catch((err: unknown) => {
          if (signal.aborted) return;
          setState({ status: "error", message: err instanceof Error ? err.message : "Something went wrong" });
        });
    },
    [ticker],
  );

  useEffect(() => {
    const ctrl = new AbortController();
    load(ctrl.signal);
    return () => ctrl.abort();
  }, [load, attempt]);

  const data = state.status === "success" ? state.data : null;
  const f = data?.forensics;

  return (
    <section id="forensics" className="space-y-5 scroll-mt-20" aria-label="Financial forensics">
      <div className={card}>
        <div className="flex items-center gap-2">
          <ShieldAlert className="h-5 w-5 text-blue-600" />
          <h2 className="text-xl font-extrabold">Financial Forensics</h2>
        </div>
        <p className="mt-1 max-w-2xl text-sm text-slate-600">
          Screens the financial statements for accounting red flags. A flag is a reason to look closer, not proof of wrongdoing.
        </p>
      </div>

      {state.status === "loading" && (
        <div role="status" aria-label="Loading forensic analysis" className={`${card} space-y-3`}>
          <div className="h-4 w-1/3 animate-pulse rounded bg-slate-200" />
          <div className="h-40 animate-pulse rounded-xl bg-slate-100" />
        </div>
      )}

      {state.status === "error" && (
        <div className={`${card} flex items-center justify-between gap-4 border-rose-200 bg-rose-50`}>
          <p className="text-sm text-rose-800">Could not load forensic analysis: {state.message}</p>
          <button
            onClick={() => {
              setState({ status: "loading" });
              setAttempt((a) => a + 1);
            }}
            className="flex items-center gap-2 rounded-xl bg-slate-900 px-3 py-2 text-sm font-semibold text-white hover:bg-slate-800"
          >
            <RotateCw className="h-4 w-4" /> Retry
          </button>
        </div>
      )}

      {data && (
        <>
          {data.warnings && data.warnings.length > 0 && (
            <div className="flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50 p-3 text-sm text-amber-800">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{data.warnings.join(" · ")}</span>
            </div>
          )}

          <div className={`${card} flex flex-wrap items-center justify-between gap-4`}>
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Forensic verdict</div>
              <div className="mt-1 flex flex-wrap items-center gap-3">
                <span className={`rounded-md border px-2.5 py-0.5 text-xs font-bold ${SIGNAL_BADGE[data.signal]}`}>{SIGNAL_LABEL[data.signal]}</span>
                <span className="font-mono text-sm text-slate-600">
                  score {signed(data.score)}
                  {f && ` · severity F ${f.severity.toFixed(2)}`}
                </span>
                {f && (
                  <span className="text-xs text-slate-500">
                    {f.fiscalQuarter}, period end {f.period}, usable from {f.publicFrom}
                  </span>
                )}
              </div>
              {data.summary && <p className="mt-2 text-sm text-slate-600">{data.summary}</p>}
            </div>
            <div className="w-40 text-right">
              <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-400">Data quality</div>
              <div className="text-xl font-bold">{pct(data.confidence)}</div>
              <div className="mt-1 h-1.5 w-full rounded bg-slate-100">
                <div className={`h-1.5 rounded ${confidenceBar(data.confidence)}`} style={{ width: pct(data.confidence) }} />
              </div>
            </div>
          </div>

          {f ? (
            <>
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <div className={card}>
                  <h2 className={heading}>Red flags</h2>
                  <FlagList f={f} />
                  {(f.gates.critical_flag || f.gates.altman_distress) && (
                    <p className="mt-3 text-xs font-semibold text-rose-700">
                      {f.gates.critical_flag && "Synthesis gate: BUY is capped at HOLD. "}
                      {f.gates.altman_distress && "Synthesis gate: distress with a negative combined score forces AVOID."}
                    </p>
                  )}
                </div>
                {f.companyType === "non-bank" && f.mScore != null ? (
                  <div className={`${card} space-y-6`}>
                    <h2 className={heading}>Literature models</h2>
                    <Gauge
                      label="Beneish M-score"
                      value={f.mScore}
                      min={-4}
                      max={0}
                      zones={[
                        { to: -2.22, name: "Normal", color: "bg-emerald-300" },
                        { to: -1.78, name: "Watch", color: "bg-amber-300" },
                        { to: 0, name: "Flag", color: "bg-rose-300" },
                      ]}
                    />
                    {f.z2 != null && (
                      <Gauge
                        label="Altman Z'' (emerging market)"
                        value={f.z2}
                        min={0}
                        max={16}
                        zones={[
                          { to: 4.15, name: "Distress", color: "bg-rose-300" },
                          { to: 5.85, name: "Grey", color: "bg-amber-300" },
                          { to: 16, name: "Safe", color: "bg-emerald-300" },
                        ]}
                      />
                    )}
                  </div>
                ) : (
                  <div className={card}>
                    <h2 className={heading}>Bank checks</h2>
                    <p className="mb-3 text-sm text-slate-600">Beneish and Altman are not valid for banks, so bank-specific checks are used.</p>
                    <dl className="grid grid-cols-2 gap-2">
                      {(data.indicators ?? []).map((i) => (
                        <div key={i.label} className="rounded-xl border border-slate-200 p-3">
                          <dt className="text-[11px] text-slate-500">{i.label}</dt>
                          <dd className="font-mono text-sm font-semibold">{i.value}</dd>
                        </div>
                      ))}
                    </dl>
                  </div>
                )}
              </div>
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <BeneishParts f={f} />
                <Models f={f} />
              </div>
              <History f={f} />
            </>
          ) : (
            <p className={`${card} text-sm text-slate-500`}>Demo data only (mock mode). Run the backend and unset NEXT_PUBLIC_USE_MOCK_FORENSICS.</p>
          )}
        </>
      )}
    </section>
  );
}
