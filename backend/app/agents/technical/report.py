"""Report generation for the technical agent: numbers decide, the local LLM only writes.

    model output + indicators + measured reliability
        -> deterministic FACT SHEET (every fact has an id: D1, M1, T1, I1, R1, Q1 ...)
        -> local LLM (Ollama) writes summary / findings / risks as JSON, citing fact ids
        -> VERIFIER: stance matches, ids exist, every number appears in the fact sheet, no
           forecasting language, reliability caveat present.  One retry with the problems listed.
        -> if Ollama is down, times out or fails verification twice: deterministic template report.

The LLM never sees raw prices, never picks the stance and never writes the evidence list (that is
built from the cited facts). Reports are cached on disk by a hash of the fact sheet so repeated
page views and the demo never wait for the model.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from app.agents.technical.explain import PHRASES
from app.agents.technical.model import ARTIFACT_DIR, Prediction
from app.ingestion.prices import PRICE_SOURCE
from app.llm import client as llm
from app.schemas.agent_output import Evidence, Stance

log = logging.getLogger(__name__)

PROMPT_VERSION = "tech-report-v4"  # v3: regime-neutral confidence; v4: conformal 90% range
CACHE_DIR = ARTIFACT_DIR / "reports"
CARD_SOURCE = "MARS technical model card (walk-forward evaluation on PSX data)"
MODEL_SOURCE = "MARS technical model (calibrated Random Forest)"
DISCLAIMER = " This describes past price behaviour and model estimates; it is not a forecast."
STANCE_WORD = {Stance.BULLISH: "positive", Stance.NEUTRAL: "neutral", Stance.BEARISH: "negative"}

EXTRA_PHRASES = {
    "log_vol_ratio": (
        "trading volume is above its recent average",
        "trading volume is below its recent average",
    ),
    "log_amihud": (
        "the stock trades more liquidly than usual",
        "the stock trades less liquidly than usual",
    ),
}
BANNED = re.compile(
    r"\b(will (?:rise|fall|increase|decrease|go up|go down|drop|surge|rally"
    r"|outperform|underperform)"
    r"|guarantee[sd]?|certain(?:ly)?|definitely|sure to|risk[- ]free|you should (?:buy|sell)"
    r"|buy now|sell now)\b",
    re.I,
)
CAVEAT_WORDS = (
    "weak",
    "limited",
    "not distinguishable",
    "guess",
    "coin",
    "uncertain",
    "unreliable",
    "low confidence",
    "little",
    "not reliable",
    "cannot reliably",
)


# --------------------------------------------------------------------------- data classes
@dataclass
class FactContext:
    ticker: str
    last_date: pd.Timestamp
    n_days: int
    stance: Stance
    pred: Prediction
    card: dict | None
    drivers_score: list[dict]
    drivers_move: list[dict]
    last: pd.Series  # raw indicators on the last day
    risks: list[str]
    warnings: list[str]
    freshness: float
    train_base: list[float] = field(default_factory=lambda: [0.24, 0.52, 0.24])
    regime: str | None = None
    reliability: dict | None = None  # model.reliability_for(...) result used for confidence
    range90: dict | None = None  # conformal.range_pct(...) result (None for old artifacts)


@dataclass
class ReportDraft:
    summary: str
    key_findings: list[str]
    risks: list[str]
    what_would_change: str
    source: str = "template"  # "ollama" | "template"
    llm_model: str | None = None
    verified: bool = True
    pending: bool = False  # True: an LLM report can still be requested
    cached: bool = False
    attempts: int = 0
    notes: list[str] = field(default_factory=list)
    citations: dict = field(default_factory=lambda: {"key_findings": [], "risks": []})
    generated_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )

    def meta(self, facts: list[dict]) -> dict:
        return {
            "source": self.source,
            "llm_model": self.llm_model,
            "verified": self.verified,
            "pending": self.pending,
            "cached": self.cached,
            "attempts": self.attempts,
            "notes": self.notes,
            "citations": self.citations,
            "generated_at": self.generated_at,
            "what_would_change": self.what_would_change,
            "facts": facts,
            "prompt_version": PROMPT_VERSION,
        }


# --------------------------------------------------------------------------- fact sheet
def _f(x, spec: str, default: str = "n/a") -> str:
    try:
        return default if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)
    except (TypeError, ValueError):
        return default


def raw_text(feature: str, r: pd.Series) -> str:
    g = r.get
    return {
        "px_sma50": f"close {_f(g('close'), '.2f')} vs 50-day average {_f(g('sma50'), '.2f')}",
        "px_sma200": f"close {_f(g('close'), '.2f')} vs 200-day average {_f(g('sma200'), '.2f')}",
        "sma50_sma200": f"50-day average {_f(g('sma50'), '.2f')} vs 200-day average "
        f"{_f(g('sma200'), '.2f')}",
        "macd_hist": f"MACD histogram {_f(g('macd_hist'), '.3f')}",
        "adx_dir": f"ADX {_f(g('adx14'), '.1f')}",
        "mom_12_1": f"12-1 month return {_f(g('mom_12_1'), '+.1%')}",
        "ret_6m": f"6-month return {_f(g('ret_6m'), '+.1%')}",
        "rsi_zone": f"RSI {_f(g('rsi14'), '.1f')}",
        "rs_3m": f"3-month return vs KSE-100 {_f(g('rs_3m'), '+.1%')}",
        "rs_6m": f"6-month return vs KSE-100 {_f(g('rs_6m'), '+.1%')}",
        "vol_pctile": f"20-day volatility {_f(g('vol20'), '.1%')}, higher than "
        f"{_f(g('vol_pctile'), '.0%')} of the past year",
        "atr_pct": f"average daily range {_f(g('atr_pct'), '.2%')} of price",
        "drawdown": f"{_f(g('drawdown_252'), '.1%')} from its 1-year high",
        "bollinger": f"Bollinger %B {_f(g('bb_pctb'), '.2f')}",
        "log_vol_ratio": f"volume {_f(math.exp(g('log_vol_ratio')) if g('log_vol_ratio') == g('log_vol_ratio') else None, '.2f')}x its 20-day average",  # noqa: E501
        "log_amihud": f"Amihud illiquidity index (log) {_f(g('log_amihud'), '.2f')}, "
        "lower means easier to trade",
    }.get(feature, feature)


def reading(feature: str, value: float) -> str:
    pair = PHRASES.get(feature) or EXTRA_PHRASES.get(feature)
    return pair[0 if value > 0 else 1] if pair else feature


def _ci(c: list | None) -> str:
    return f"{c[0]:.0%} to {c[1]:.0%}" if c else "n/a"


def build_facts(c: FactContext) -> list[dict]:
    F: list[dict] = []

    def add(fid: str, kind: str, text: str) -> None:
        F.append({"id": fid, "kind": kind, "text": text})

    p, card = c.pred, c.card
    add(
        "D1",
        "data",
        f"Latest price used: {c.last_date.date()} ({c.n_days} trading days of history). "
        f"Source: {PRICE_SOURCE}.",
    )
    stale = [w for w in c.warnings if w.startswith("Stale data")]
    if stale:
        add("D2", "data", stale[0] + ".")
    b = c.train_base
    add(
        "M1",
        "model",
        f"Model estimate for the next ~20 trading days relative to the KSE-100 index: clearly "
        f"outperform (BUY class) {p.probs['BUY']:.0%}, roughly in line (HOLD class) "
        f"{p.probs['HOLD']:.0%}, clearly underperform (AVOID class) {p.probs['AVOID']:.0%}. "
        f"Typical frequencies in the training history: {b[2]:.0%}, {b[1]:.0%} and {b[0]:.0%}.",
    )
    if p.decision == "threshold":
        lo, hi = p.thresholds_scaled
        m2 = (
            f"Technical stance: {STANCE_WORD[c.stance]}. Directional score {p.score:+.2f} on a "
            f"scale from -1 to +1 (positive only above {hi:+.2f}, negative only below {lo:+.2f})."
        )
    else:
        m2 = (
            f"Technical stance: {STANCE_WORD[c.stance]}. The stance is the model's own class "
            f"prediction, which is class-balanced, so it names a positive or negative stance more "
            f"readily than the calibrated odds in M1 suggest; M1 is the better guide to how "
            f"likely each outcome is. Directional score {p.score:+.2f} on a scale from -1 to +1."
        )
    add("M2", "model", m2)
    tail_base = (card or {}).get("tail", {}).get("tail_base_rate")
    add(
        "M3",
        "model",
        f"Probability of a big move versus the index in either direction: {p.p_big_move:.0%}"
        + (f" (typical level in testing: {tail_base:.0%})." if tail_base else "."),
    )
    r9 = c.range90
    if r9:
        cov = r9.get("coverage_measured")
        add(
            "M4",
            "model",
            f"{r9['coverage_target']:.0%} range for the return relative to the KSE-100 over the "
            f"next {r9['horizon_days']} trading days: {r9['low_pct']:+.1f}% to "
            f"{r9['high_pct']:+.1f}%. "
            "Ranges built this way are meant to contain the outcome 90% of the time"
            + (f"; in out-of-sample testing they contained it {cov:.1%} of the time "
               f"({r9.get('coverage_scope', 'all stocks')}, {r9.get('coverage_n')} stock-days)."
               if cov else ".")
            + " A wide range means the model cannot narrow the outcome down much.",
        )
    for i, d in enumerate(c.drivers_score, 1):
        add(
            f"T{i}",
            "driver",
            f"Driver of the directional score: {reading(d['feature'], d['value'])} "
            f"({raw_text(d['feature'], c.last)}). "
            f"Effect on the score: {d['effect_score']:+.2f} points.",
        )
    for i, d in enumerate(c.drivers_move, 1):
        add(
            f"V{i}",
            "driver",
            f"Driver of the big-move probability: {reading(d['feature'], d['value'])} "
            f"({raw_text(d['feature'], c.last)}). "
            f"Effect: {d['effect_move'] * 100:+.1f} percentage points.",
        )
    for i, f in enumerate(
        [
            "px_sma50",
            "px_sma200",
            "rsi_zone",
            "adx_dir",
            "vol_pctile",
            "drawdown",
            "rs_3m",
            "rs_6m",
        ],
        1,
    ):
        add(f"I{i}", "indicator", f"Indicator: {raw_text(f, c.last)}.")
    for i, r in enumerate(c.risks, 1):
        add(f"R{i}", "risk", r)
    if card:
        ba, tl, dr, calls = card["bal_acc"], card["tail"], card["direction"], card["calls"]
        add(
            "Q1",
            "reliability",
            f"Out-of-sample test {card['oos_period']} ({card['n_oos']} stock-days, "
            f"{card['n_folds']} "
            f"yearly folds, 10 PSX stocks): balanced accuracy {ba['value']:.0%} versus "
            f"{ba['chance']:.0%} for guessing (95% interval {_ci(ba['ci'])}).",
        )
        add(
            "Q2",
            "reliability",
            f"Big-move signal: AUC {tl['auc']:.2f} (0.50 is guessing, 1.00 is perfect), "
            + (
                "statistically distinguishable from guessing. "
                if card["verdict"]["big_move_signal_established"]  # noqa: E501
                else "not statistically distinguishable from guessing. "
            )
            + f"One simple indicator, average daily range, alone scores {tl['atr_only_auc']:.2f}.",
        )
        add(
            "Q3",
            "reliability",
            f"Direction signal (up versus down when a big move happens): AUC {dr['auc']:.2f}, "
            f"95% interval {dr['ci'][0]:.2f} to {dr['ci'][1]:.2f}; "
            + (
                "statistically distinguishable from a coin flip."
                if card["verdict"]["direction_signal_established"]
                else "not statistically distinguishable from a coin flip."
            ),
        )
        add(
            "Q4",
            "reliability",
            f"In the tests, positive-stance days were followed by a clear outperformance "
            f"{calls['buy']['hit']:.0%} of the time versus {calls['buy']['base']:.0%} normally; "
            f"negative-stance days were followed by a clear underperformance "
            f"{calls['avoid']['hit']:.0%} of the time versus "
            f"{calls['avoid']['base']:.0%} normally.",
        )
        if card.get("by_regime"):
            parts = []
            for name, v in card["by_regime"].items():
                parts.append(
                    f"{'KSE-100 downtrend' if 'down' in name else 'KSE-100 uptrend'} "
                    f"{v['bal_acc']:.0%} ({v['n']} stock-days)"
                )
            add("Q5", "reliability", "Balanced accuracy by market trend: " + "; ".join(parts) + ".")
        if c.reliability is not None and c.regime and c.reliability.get("regime_skill"):
            words = (
                "KSE-100 below its 200-day average (downtrend)"
                if "down" in c.regime
                else "KSE-100 above its 200-day average (uptrend)"
                if "up" in c.regime
                else "unknown (too little index history)"
            )
            add(
                "Q6",
                "reliability",
                f"Current market regime: {words}. On past days of this kind the model was "
                f"{c.reliability['regime_skill']['value']:.0%} of the way from guessing to "
                f"perfect; this is shown for context only, and the confidence uses the overall "
                f"figure of {c.reliability['value']:.0%}.",
            )
    else:
        add(
            "Q1",
            "reliability",
            "No out-of-sample evaluation file was found, so the reliability of "
            "this model could not be reported.",
        )
    return F


def facts_hash(facts: list[dict], model_name: str) -> str:
    blob = json.dumps([[f["id"], f["text"]] for f in facts] + [PROMPT_VERSION, model_name])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- template fallback
def template_report(c: FactContext, facts: list[dict]) -> ReportDraft:
    p, card = c.pred, c.card
    b = c.train_base
    direction_ok = bool(card and card["verdict"]["direction_signal_established"])
    big_ok = bool(card and card["verdict"].get("big_move_signal_established"))
    caveat = (
        " In back-tests the model's ability to tell up from down was not distinguishable from "
        "guessing, so the direction is weak information; "
        + (
            "it was somewhat better at flagging when a big move is more or less likely than usual."
            if big_ok
            else "its ability to flag big moves was not established either."
        )
        if card and not direction_ok
        else (
            " Back-tests found a measurable directional signal."
            if direction_ok
            else " No back-test evidence was available for this model."
        )
    )
    summary = (
        f"{c.ticker}: the model puts about {p.probs['BUY']:.0%} on clearly beating the KSE-100 "
        f"over the next ~20 trading days, {p.probs['HOLD']:.0%} on roughly matching it and "
        f"{p.probs['AVOID']:.0%} on clearly lagging it (typical: {b[2]:.0%}, {b[1]:.0%}, "
        f"{b[0]:.0%}). Technical stance: {STANCE_WORD[c.stance]}.{caveat}"
    )
    findings = [
        f"{reading(d['feature'], d['value']).capitalize()} ({raw_text(d['feature'], c.last)})."
        for d in c.drivers_score
    ]
    findings.append(
        f"The probability of a big move versus the index is {p.p_big_move:.0%}"
        + (f", against a typical {card['tail']['tail_base_rate']:.0%}." if card else ".")
    )
    risks = list(c.risks)
    if card and not direction_ok:
        risks.append(
            "The model's up-versus-down signal is not reliable in back-tests; do not rely "
            "on it alone."
        )
    wc = (
        "A change in the main drivers above, or a sharp change in volatility, would change this "
        "reading. It is recomputed whenever new price data is loaded."
    )
    return ReportDraft(
        summary + DISCLAIMER,
        findings,
        risks,
        wc,
        source="template",
        citations={
            "key_findings": [[f"T{i + 1}"] for i in range(len(c.drivers_score))] + [["M3"]],
            "risks": [],
        },
    )


# --------------------------------------------------------------------------- verification
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_NUM = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


def _numbers(text: str) -> tuple[set[str], set[float]]:
    text = _THOUSANDS.sub("", text)
    dates = set(_ISO.findall(text))
    rest = _ISO.sub(" ", text)
    return dates, {round(float(m), 6) for m in _NUM.findall(rest)}


def verify(obj: dict, facts: list[dict], stance: Stance, card: dict | None) -> list[str]:
    problems: list[str] = []
    ids = {f["id"] for f in facts}
    fact_text = " ".join(f["text"] for f in facts)
    f_dates, f_nums = _numbers(fact_text)

    if str(obj.get("stance", "")).lower() != stance.value:
        problems.append(f'"stance" must be exactly "{stance.value}"')
    for key in ("summary", "what_would_change_the_view"):
        if not isinstance(obj.get(key), str) or len(obj[key].strip()) < 20:
            problems.append(f'"{key}" must be a sentence or two of text')
    for key, lo, hi in (("key_findings", 2, 6), ("risks", 1, 5)):
        items = obj.get(key)
        if not isinstance(items, list) or not (lo <= len(items) <= hi):
            problems.append(f'"{key}" must be a list of {lo}-{hi} items')
            continue
        for it in items:
            if (
                not isinstance(it, dict)
                or not isinstance(it.get("text"), str)
                or not isinstance(it.get("facts"), list)
                or not it["facts"]
            ):
                problems.append(f'every item in "{key}" needs "text" and a non-empty "facts" list')
            elif not set(map(str, it["facts"])) <= ids:
                bad = sorted(set(map(str, it["facts"])) - ids)
                problems.append(f"unknown fact ids cited: {bad}")
    if problems:
        return problems

    texts = [obj["summary"], obj["what_would_change_the_view"]] + [
        it["text"] for k in ("key_findings", "risks") for it in obj[k]
    ]
    whole = " ".join(texts)
    dates, nums = _numbers(whole)
    bad_nums = sorted(n for n in nums if n not in f_nums)
    if bad_nums:
        problems.append(
            "these numbers are not in the fact sheet (copy numbers exactly, no "
            f"arithmetic): {bad_nums}"
        )
    if dates - f_dates:
        problems.append(f"dates not in the fact sheet: {sorted(dates - f_dates)}")
    m = BANNED.search(whole)
    if m:
        problems.append(f'forbidden forecasting/advice wording: "{m.group(0)}"')
    if (
        card
        and not card["verdict"]["direction_signal_established"]
        and not any(w in whole.lower() for w in CAVEAT_WORDS)
    ):
        problems.append(
            "the summary must say plainly that the up-versus-down signal is weak/not "
            "reliable (see fact Q3)"
        )
    return problems


# --------------------------------------------------------------------------- LLM call
SYSTEM = (
    "You are the report writer for MARS, a decision-support tool for investors in the Pakistan "
    "Stock Exchange. You turn a numbered FACT SHEET, produced by a trained statistical model, into "
    "a short plain-English technical report for a non-expert.\n"
    "Rules:\n"
    "1. Use ONLY the facts given. No outside knowledge; never invent numbers, dates, causes, news "
    "or prices.\n"
    "2. Copy every number exactly as written in the facts (same digits, same rounding). Do no "
    "arithmetic and no unit conversion.\n"
    "3. For every key finding and risk, list the ids of the facts that support it.\n"
    "4. Describe probabilities and past behaviour. Never predict ('will rise') and never give "
    "instructions ('you should buy').\n"
    "5. Be honest about limits: if the facts say the up-versus-down signal is not reliable, say so "
    "plainly in the summary.\n"
    "6. Explain jargon briefly. Keep it short.\n"
    "7. Return ONLY one JSON object, no markdown."
)

SCHEMA = (
    '{"stance": "<copy the REQUIRED STANCE>",\n'
    ' "summary": "2-4 sentences: what the model estimates, the stance, and how far to trust it",\n'
    ' "key_findings": [{"text": "one sentence", "facts": ["T1", "I2"]}],   // 3-5 items\n'
    ' "risks": [{"text": "one sentence", "facts": ["R1"]}],               // 2-4 items\n'
    ' "what_would_change_the_view": "1-2 sentences"}'
)


def build_prompt(ticker: str, stance: Stance, facts: list[dict]) -> str:
    lines = "\n".join(f"{f['id']}: {f['text']}" for f in facts)
    return (
        f"TICKER: {ticker}\nREQUIRED STANCE (copy exactly): {stance.value}\n\nFACT SHEET\n{lines}\n"
        f"\nReturn a JSON object with exactly this shape:\n{SCHEMA}"
    )


def _parse(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    return json.loads(t)


async def llm_report(c: FactContext, facts: list[dict]) -> ReportDraft:
    prompt = build_prompt(c.ticker, c.stance, facts)
    problems: list[str] = []
    last_err = ""
    for attempt in (1, 2):
        user = (
            prompt
            if not problems
            else (
                prompt
                + "\n\nYour previous answer was rejected for these problems:\n- "
                + "\n- ".join(problems)
                + "\nFix them and return the full JSON again."
            )
        )
        raw = await llm.complete_json(user, SYSTEM, max_tokens=900)
        try:
            obj = _parse(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            problems, last_err = [f"output was not valid JSON ({exc})"], "invalid JSON"
            continue
        problems = verify(obj, facts, c.stance, c.card)
        if not problems:
            return ReportDraft(
                summary=obj["summary"].strip() + DISCLAIMER,
                key_findings=[i["text"].strip() for i in obj["key_findings"]],
                risks=[i["text"].strip() for i in obj["risks"]],
                what_would_change=obj["what_would_change_the_view"].strip(),
                source="ollama" if llm.get_settings().llm_provider == "ollama" else "llm",
                llm_model=llm.active_model(),
                verified=True,
                attempts=attempt,
                citations={
                    "key_findings": [[str(x) for x in i["facts"]] for i in obj["key_findings"]],
                    "risks": [[str(x) for x in i["facts"]] for i in obj["risks"]],
                },
            )
        last_err = "; ".join(problems)
    raise llm.LLMUnavailable(f"LLM output failed verification twice: {last_err}")


# --------------------------------------------------------------------------- cache + dedupe
_inflight: dict[str, asyncio.Task] = {}


def _cache_path(c: FactContext, key: str):
    return CACHE_DIR / f"{c.ticker}_{c.last_date.date()}_{key}.json"


def _read_cache(c: FactContext, key: str) -> ReportDraft | None:
    p = _cache_path(c, key)
    try:
        if p.exists():
            d = ReportDraft(**json.loads(p.read_text(encoding="utf-8")))
            d.cached, d.pending = True, False
            return d
    except Exception:  # noqa: BLE001  corrupt cache file -> regenerate
        log.warning("ignoring unreadable report cache %s", p)
    return None


def _write_cache(c: FactContext, key: str, d: ReportDraft) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(c, key).write_text(json.dumps(d.__dict__, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("could not write report cache: %s", exc)


async def _generate_once(c: FactContext, facts: list[dict], key: str) -> ReportDraft:
    """Concurrent requests for the same fact sheet (e.g. React strict-mode double fetch) share ONE
    LLM call. shield() keeps the generation alive if a browser tab disconnects."""
    task = _inflight.get(key)
    if task is None:
        task = asyncio.create_task(llm_report(c, facts))
        _inflight[key] = task
        task.add_done_callback(lambda _t: _inflight.pop(key, None))
    return await asyncio.shield(task)


async def make_report(c: FactContext, facts: list[dict], mode: str) -> ReportDraft:
    """mode: template | auto | llm | refresh   (see settings.technical_report_mode)."""
    draft = template_report(c, facts)
    if mode == "template":
        return draft
    key = facts_hash(facts, llm.active_model())
    if mode != "refresh":
        cached = _read_cache(c, key)
        if cached:
            return cached
    if mode == "auto":
        draft.pending = True
        draft.notes.append("LLM report not generated yet; showing the template text.")
        return draft
    try:
        out = await _generate_once(c, facts, key)
    except Exception as exc:  # noqa: BLE001  Ollama down / timeout / verification failed
        log.warning("LLM report failed for %s: %s", c.ticker, exc)
        draft.notes.append(f"LLM report unavailable ({exc}). Showing the template text instead.")
        return draft
    _write_cache(c, key, out)
    return out


# --------------------------------------------------------------------------- evidence
def evidence_from_facts(
    facts: list[dict], draft: ReportDraft, as_of: pd.Timestamp
) -> list[Evidence]:
    """Evidence is built from the facts (cited ones first), never written by the LLM."""
    cited = [
        i
        for lst in draft.citations.get("key_findings", []) + draft.citations.get("risks", [])
        for i in lst
    ]
    want = ["M1"] + cited + ["Q3"]
    by_id = {f["id"]: f for f in facts}
    seen, out = set(), []
    for fid in want:
        f = by_id.get(fid)
        if not f or fid in seen or f["kind"] == "risk":
            continue
        seen.add(fid)
        src = (
            CARD_SOURCE
            if f["kind"] == "reliability"
            else MODEL_SOURCE
            if f["kind"] in ("model", "driver")
            else PRICE_SOURCE
        )
        out.append(
            Evidence(
                claim=f["text"].rstrip("."),
                source_name=src,
                source_type="model"
                if f["kind"] in ("model", "driver", "reliability")
                else "price_data",
                excerpt=f"fact {fid}, as of {as_of.date()}",
            )
        )
        if len(out) >= 8:
            break
    return out
