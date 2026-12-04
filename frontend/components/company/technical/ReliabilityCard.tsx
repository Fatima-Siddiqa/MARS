import { CheckCircle2, MinusCircle } from "lucide-react";
import type { ConfidenceParts, TechnicalReliability } from "@/lib/types";

const card = "rounded-2xl border border-slate-200 bg-white p-6 shadow-sm";
const p0 = (x: number | null | undefined) => (x == null ? "n/a" : `${Math.round(x * 100)}%`);

function Verdict({ ok, children }: { ok: boolean; children: React.ReactNode }) {
  const Icon = ok ? CheckCircle2 : MinusCircle;
  return (
    <li className="flex items-start gap-2 text-sm">
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${ok ? "text-emerald-600" : "text-amber-600"}`} />
      <span className="text-slate-700">{children}</span>
    </li>
  );
}

export default function ReliabilityCard({
  r,
  parts,
}: {
  r: TechnicalReliability;
  parts?: ConfidenceParts;
}) {
  const folds = r.by_fold;
  return (
    <div className={card}>
      <h2 className="text-xs font-bold uppercase tracking-wide text-slate-800">How far to trust it</h2>
      <p className="mt-1 text-xs text-slate-500">
        Honest out-of-sample test on {r.n_oos.toLocaleString()} stock-days ({r.oos_period.replace("..", " to ")}), {r.n_folds} yearly folds, never trained on the
        period being scored.
      </p>

      <ul className="mt-4 space-y-2.5">
        <Verdict ok={r.verdict.big_move_signal_established}>
          <b>Big moves vs normal days:</b> {r.verdict.big_move_signal_established ? "a real but modest signal" : "not distinguishable from guessing"} (AUC{" "}
          {r.tail.auc.toFixed(2)}, 0.50 = guessing). One simple indicator, average daily range, alone scores {r.tail.atr_only_auc.toFixed(2)}.
        </Verdict>
        <Verdict ok={r.verdict.direction_signal_established}>
          <b>Up vs down:</b> {r.verdict.direction_signal_established ? "a measurable signal" : "not distinguishable from a coin flip"} (AUC {r.direction.auc.toFixed(2)}, 95%
          range {r.direction.ci[0].toFixed(2)} to {r.direction.ci[1].toFixed(2)}).
        </Verdict>
        <Verdict ok={r.bal_acc.beats_random}>
          <b>Three-way accuracy:</b> {p0(r.bal_acc.value)} balanced accuracy vs {p0(r.bal_acc.chance)} for guessing (95% range {p0(r.bal_acc.ci[0])} to{" "}
          {p0(r.bal_acc.ci[1])}).
        </Verdict>
        {r.conformal && (
          <Verdict ok={Math.abs(r.conformal.coverage - r.conformal.target_coverage) <= 0.03}>
            <b>{p0(r.conformal.target_coverage)} ranges:</b> the real 20-day result fell inside the stated range {p0(r.conformal.coverage)} of the time (95% range{" "}
            {p0(r.conformal.coverage_ci[0])} to {p0(r.conformal.coverage_ci[1])}). Typical width {r.conformal.median_width_pct.toFixed(1)} percentage points
            {r.conformal.mean_width_z < r.conformal.mean_width_z_no_model ? ", slightly narrower than without the model" : ", no narrower than without the model"}.
          </Verdict>
        )}
      </ul>

      <div className="mt-4 grid grid-cols-2 gap-2 text-xs">
        <div className="rounded-xl border border-slate-200 p-3">
          <div className="text-slate-500">Positive-stance days that really outperformed</div>
          <div className="mt-0.5 font-mono text-sm font-semibold">
            {p0(r.calls.buy.hit)} <span className="font-normal text-slate-400">vs {p0(r.calls.buy.base)} normally</span>
          </div>
        </div>
        <div className="rounded-xl border border-slate-200 p-3">
          <div className="text-slate-500">Negative-stance days that really underperformed</div>
          <div className="mt-0.5 font-mono text-sm font-semibold">
            {p0(r.calls.avoid.hit)} <span className="font-normal text-slate-400">vs {p0(r.calls.avoid.base)} normally</span>
          </div>
        </div>
      </div>

      {folds.length > 0 && (
        <div className="mt-4">
          <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400">Balanced accuracy per test year (line = guessing)</div>
          <div className="flex items-end gap-3">
            {folds.map((f) => {
              const v = f.bal_acc ?? 0;
              const h = Math.max(4, ((v - 0.25) / 0.2) * 64); // 25%..45% mapped to the bar height
              return (
                <div key={f.fold} className="flex flex-1 flex-col items-center gap-1">
                  <div className="relative flex h-16 w-full items-end rounded bg-slate-50">
                    <div className={`w-full rounded ${v > r.bal_acc.chance ? "bg-indigo-400" : "bg-slate-300"}`} style={{ height: `${h}px` }} />
                    <div className="absolute left-0 w-full border-t border-dashed border-slate-400" style={{ bottom: `${((r.bal_acc.chance - 0.25) / 0.2) * 64}px` }} />
                  </div>
                  <div className="text-[10px] text-slate-500">
                    {f.fold.slice(0, 4)} · {p0(f.bal_acc)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      <div className="mt-4 rounded-xl bg-slate-50 p-3 text-xs text-slate-600">
        <b>Track record vs guessing</b> = model reliability × data quality
        {parts ? ` = ${p0(parts.model_reliability)} × ${p0(parts.data_quality)}` : ""}. Reliability is the share of the way from guessing to perfect that the model
        achieved out-of-sample across all market conditions, so the number stays low until the model proves more. The synthesis agent uses this number to
        weight agents. The <b>range accuracy</b> on the bar is a different measure: how often this stock&apos;s stated 90% range contained the real 20-day
        result in back-tests.
        {parts?.regime && parts.regime_skill
          ? ` Current market regime: ${parts.regime}; on such days the model scored ${p0(parts.regime_skill.value)} (context only: weighting agents by regime is done by the synthesis agent).`
          : ""}
        {parts?.conviction ? ` This call's conviction: ${parts.conviction} (shown for context; it only changes the number once back-tests prove strong calls are more accurate).` : ""}
      </div>
    </div>
  );
}
