import type { TechnicalDriver, TechnicalModel } from "@/lib/types";

const card = "rounded-2xl border border-slate-200 bg-white p-6 shadow-sm";
const p0 = (x: number) => `${Math.round(x * 100)}%`;
const signed = (x: number, d = 2) => `${x >= 0 ? "+" : ""}${x.toFixed(d)}`;

/** One probability bar with a tick showing how often this outcome happens in the training history. */
function ProbBar({ label, value, base, color }: { label: string; value: number; base: number; color: string }) {
  return (
    <li>
      <div className="mb-1 flex justify-between text-xs text-slate-600">
        <span>{label}</span>
        <span className="font-mono">
          <span className="font-semibold text-slate-900">{p0(value)}</span> <span className="text-slate-400">(typical {p0(base)})</span>
        </span>
      </div>
      <div className="relative h-2.5 rounded bg-slate-100">
        <div className={`h-2.5 rounded ${color}`} style={{ width: p0(Math.min(value, 1)) }} />
        <div className="absolute -top-0.5 h-3.5 w-0.5 bg-slate-500" style={{ left: p0(Math.min(base, 1)) }} title={`Typical: ${p0(base)}`} />
      </div>
    </li>
  );
}

/** Score on -1..+1. With the legacy threshold rule the stance zones are shaded; with the argmax
 *  rule (default) the stance is the model's most likely class and the score's sign agrees with it. */
function ScoreGauge({ score, below, above }: { score: number; below?: number; above?: number }) {
  const pos = (v: number) => `${((Math.max(-1, Math.min(1, v)) + 1) / 2) * 100}%`;
  const zones = below != null && above != null;
  return (
    <div>
      <div className="mb-1 flex justify-between text-[11px] text-slate-500">
        <span>Negative</span>
        <span>Directional score {signed(score)}</span>
        <span>Positive</span>
      </div>
      <div className="relative h-3 rounded bg-slate-100">
        {zones && <div className="absolute left-0 top-0 h-3 rounded-l bg-rose-100" style={{ width: pos(below) }} />}
        {zones && <div className="absolute right-0 top-0 h-3 rounded-r bg-emerald-100" style={{ width: `${100 - parseFloat(pos(above))}%` }} />}
        <div className="absolute left-1/2 top-0 h-3 w-px bg-slate-300" />
        <div
          className="absolute -top-1 h-5 w-2 -translate-x-1/2 rounded bg-slate-900"
          style={{ left: pos(score) }}
          aria-label={`score ${signed(score)}`}
        />
      </div>
      <p className="mt-1 text-[11px] text-slate-400">
        {zones
          ? `Shaded zones are where the model calls a stance (below ${signed(below)} / above ${signed(above)}). In between it stays neutral.`
          : "The stance is the model's most likely outcome (outperform / in line / underperform). The score is the outperform-minus-underperform odds; its sign agrees with the stance."}
      </p>
    </div>
  );
}

function Drivers({ title, items, unit }: { title: string; items: TechnicalDriver[]; unit: (e: number) => string }) {
  if (items.length === 0) return null;
  return (
    <div>
      <h3 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-400">{title}</h3>
      <ul className="space-y-1.5">
        {items.map((d) => (
          <li key={d.feature} className="flex items-start justify-between gap-3 text-xs">
            <span className="min-w-0 text-slate-600">
              <span className="capitalize">{d.reading}</span> <span className="text-slate-400">({d.raw})</span>
            </span>
            <span className={`shrink-0 font-mono font-semibold ${d.effect >= 0 ? "text-emerald-700" : "text-rose-700"}`}>{unit(d.effect)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default function ModelEstimateCard({ model, score }: { model: TechnicalModel; score: number }) {
  const { probabilities: p, base_rates: b } = model;
  return (
    <div className={card}>
      <h2 className="text-xs font-bold uppercase tracking-wide text-slate-800">Model estimate</h2>
      <p className="mt-1 text-xs text-slate-500">
        Next ~20 trading days, relative to the KSE-100. Probabilities are calibrated on {model.calibrated_on.replace("..", " to ")}; the model was trained on
        data up to {model.trained_through}.
      </p>

      <ul className="mt-4 space-y-3">
        <ProbBar label="Clearly outperform the index" value={p.BUY} base={b.BUY} color="bg-emerald-500" />
        <ProbBar label="Roughly in line" value={p.HOLD} base={b.HOLD} color="bg-slate-400" />
        <ProbBar label="Clearly underperform the index" value={p.AVOID} base={b.AVOID} color="bg-rose-500" />
      </ul>

      <div className="mt-5 rounded-xl bg-slate-50 p-3">
        <ProbBar
          label="Probability of a big move (either direction)"
          value={model.p_big_move}
          base={model.p_big_move_typical ?? 0.5}
          color="bg-indigo-500"
        />
        <p className="mt-2 text-[11px] text-slate-500">This is the part of the model with measured skill in back-tests (see reliability panel).</p>
      </div>

      <div className="mt-5">
        <ScoreGauge score={score} below={model.thresholds?.bearish_below} above={model.thresholds?.bullish_above} />
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 border-t border-slate-100 pt-4 sm:grid-cols-2">
        <Drivers title="What moves the score" items={model.drivers_score} unit={(e) => `${signed(e)} pts`} />
        <Drivers title="What moves the big-move odds" items={model.drivers_move} unit={(e) => `${signed(e * 100, 1)} pp`} />
      </div>
      <p className="mt-3 text-[11px] text-slate-400">
        Drivers show what happens to the output if that one indicator were neutral. They overlap and do not add up exactly.
      </p>
    </div>
  );
}
