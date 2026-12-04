# ruff: noqa: E501
"""FX agent report: the numbers decide, the local LLM (Ollama) only writes.

Same pattern as the technical agent: deterministic FACT SHEET with ids (D, S, E, I, C, X, Q, R)
-> the LLM writes JSON citing fact ids -> verifier (stance matches, ids exist, every number is in the
fact sheet, no forecasting wording, reliability caveat when reliability is low; 1 retry)
-> template report if Ollama is off, slow or fails twice. Reports are cached by fact-sheet hash.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

from app.agents.fx.core import Reading
from app.agents.fx.profiles import Profile
from app.agents.fx.scoring import ARTIFACT_DIR
from app.agents.fx.state import APPRECIATION, CALM, STRESS
from app.agents.technical.report import BANNED, CAVEAT_WORDS, _numbers, _parse
from app.ingestion.fx import FX_SOURCE, FX_SOURCE_URL
from app.ingestion.prices import PRICE_SOURCE
from app.llm import client as llm
from app.schemas.agent_output import Evidence, Stance

log = logging.getLogger(__name__)

PROMPT_VERSION = "fx-report-v4"  # v2 regime-neutral confidence; v3 stress-only stance; v4 90% ranges
CACHE_DIR = ARTIFACT_DIR / "reports"
CARD_SOURCE = "MARS FX agent walk-forward evaluation (PSX + SBP data)"
MODEL_SOURCE = "MARS FX exposure model (augmented market model, weekly returns)"
PROFILE_SOURCE = "MARS FX exposure profile (data/fx_exposure_profiles.json)"
DISCLAIMER = (
    " This describes how the stock has moved with the rupee in the past and what the current rupee"
    " move implies; it is not a forecast."
)
LOW_RELIABILITY = 0.10
STANCE_WORD = {Stance.BULLISH: "positive", Stance.NEUTRAL: "neutral", Stance.BEARISH: "negative"}
DIR_WORD = {1: "expected to gain when the rupee weakens", -1: "expected to lose when the rupee weakens",
            0: "mixed or unclear direction"}
BASIS_WORD = {"annual_report": "annual-report figures", "analyst_hypothesis": "business-model hypothesis",
              "sector_default": "sector default", "none": "no company profile"}


@dataclass
class FactContext:
    ticker: str
    profile: Profile
    reading: Reading
    stock_last: pd.Timestamp
    quality: dict
    reliability: dict
    card: dict | None
    risks: list[str]
    warnings: list[str]
    risk_pct: float | None
    scenarios: list[dict]
    range90: dict | None = None  # scoring.scenario_ranges(...) (None without a walk-forward card)


@dataclass
class ReportDraft:
    summary: str
    key_findings: list[str]
    risks: list[str]
    what_would_change: str
    source: str = "template"
    llm_model: str | None = None
    verified: bool = True
    pending: bool = False
    cached: bool = False
    attempts: int = 0
    notes: list[str] = field(default_factory=list)
    citations: dict = field(default_factory=lambda: {"key_findings": [], "risks": []})
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def meta(self, facts: list[dict]) -> dict:
        return {
            "source": self.source, "llm_model": self.llm_model, "verified": self.verified,
            "pending": self.pending, "cached": self.cached, "attempts": self.attempts,
            "notes": self.notes, "citations": self.citations, "generated_at": self.generated_at,
            "what_would_change": self.what_would_change, "facts": facts,
            "prompt_version": PROMPT_VERSION,
        }


def sg(x: float, nd: int = 2) -> str:
    """Signed number without '-0.00'."""
    return format(round(float(x), nd) + 0.0, f"+.{nd}f")


def _move(x: float | None) -> str:
    if x is None:
        return "n/a"
    return f"weakened {abs(x):.1f}%" if x > 0 else f"strengthened {abs(x):.1f}%" if x < 0 else "was unchanged"


def _basket_text(b: dict[str, float]) -> str:
    return ", ".join(f"{c} {w:.0%}" for c, w in b.items())


REGIME_RULE = (
    "stress = rupee more than 2.0% weaker over 1 month, more than 5.0% weaker over 3 months, or an "
    "unusually large 1-month move (robust z above 2.0); appreciation = the mirror image; calm otherwise"
)


# --------------------------------------------------------------------------- facts
def build_facts(c: FactContext) -> list[dict]:
    F: list[dict] = []

    def add(fid: str, kind: str, text: str) -> None:
        F.append({"id": fid, "kind": kind, "text": text})

    r, st, e, p = c.reading, c.reading.state, c.reading.exposure, c.profile
    add("D1", "data", f"Latest exchange rate used: {st.last_date}. Source: {FX_SOURCE}.")
    add("D2", "data", f"Latest stock price used: {c.stock_last.date()}. Source: {PRICE_SOURCE}.")
    stale = [w for w in c.warnings if w.startswith("Stale")]
    if stale:
        add("D3", "data", stale[0].rstrip(".") + ".")
    if st.level_usd is not None:
        add("S1", "state", f"PKR per US dollar on {st.last_date}: {st.level_usd:.2f}.")
    add(
        "S2", "state",
        f"Against this company's currency basket ({_basket_text(r.basket)}) the rupee {_move(st.chg_1m)} "
        f"over 1 month, {_move(st.chg_3m)} over 3 months and {_move(st.chg_12m)} over 12 months.",
    )
    if st.vol_1m is not None:
        add(
            "S3", "state",
            f"Rupee volatility over the last month: {st.vol_1m:.1f}% a year"
            + (f", higher than {st.vol_pctile:.0%} of the past 3 years" if st.vol_pctile is not None else "")
            + (f"; the 1-month move is {sg(st.z_1m, 1)} robust standard deviations from normal" if st.z_1m is not None else "")
            + ".",
        )
    add("S4", "state", f"FX regime: {st.regime} ({REGIME_RULE}).")
    if e.gamma_market is not None:
        add(
            "E1", "exposure",
            f"Market-implied FX exposure from {e.n_weeks} weeks of returns ({e.window_start} to "
            f"{e.window_end}): {sg(e.gamma_market)} (t-statistic {sg(e.t_market, 1)}). In that period a 1% "
            f"weaker rupee went with a {sg(e.gamma_market)}% move in the stock beyond what the KSE-100 explains.",
        )
    else:
        add("E1", "exposure", f"Too little joint history ({e.n_weeks} weeks) to estimate the exposure from prices; the profile prior is used alone.")
    add(
        "E2", "exposure",
        f"Company profile: {DIR_WORD.get(p.expected_sign, DIR_WORD[0])} (basis: {BASIS_WORD.get(p.basis, p.basis)})"
        + (f"; channels: {'; '.join(p.channels)}" if p.channels else "") + ".",
    )
    add(
        "E3", "exposure",
        f"Blended exposure used: {sg(e.gamma)} (standard error {e.se:.2f}); {e.weight_market:.0%} of it "
        f"comes from the market estimate and the rest from the profile prior ({sg(e.prior)}).",
    )
    if e.stability is not None:
        add("E4", "exposure", f"In the last {e.n_roll} rolling 2-year windows the exposure had the same sign as now {e.stability:.0%} of the time.")
    if e.shock_extra is not None:
        add(
            "E5", "exposure",
            f"In the {e.n_shock_weeks} weeks when the rupee weakened by more than 1%, the exposure was "
            f"{sg(e.shock_extra)} different from normal weeks (t-statistic {sg(e.shock_t, 1)}).",
        )
    add(
        "I1", "impact",
        (f"Estimated FX effect of the 3-month rupee move: {sg(r.impact_pct)}% of the stock's value. "
         if r.impact_pct is not None else "The 3-month rupee move is not available. ")
        + f"FX impact score {sg(r.score)} on a scale from -1 to +1. FX stance: {STANCE_WORD[r.stance]}"
        + (" (neutral: the agent only takes a side when the rupee is in a stress regime)"
           if r.stance == Stance.NEUTRAL and r.state.regime != STRESS
           else " (neutral because the exposure is too uncertain)"
           if r.stance == Stance.NEUTRAL and r.certainty["value"] < 0.30 and abs(r.score) >= 0.20 else "")
        + ".",
    )
    add(
        "I2", "impact",
        f"Exposure certainty {r.certainty['value']:.2f} on a scale from 0 to 1 (precision "
        f"{r.certainty['precision']:.2f}, sign agreement with the profile {r.certainty['sign_agreement']:.2f}, "
        f"sign stability {r.certainty['stability']:.2f}).",
    )
    for i, s in enumerate(c.scenarios, 1):
        word = "weakens" if s["pkr_move_pct"] > 0 else "strengthens"
        add(
            f"C{i}", "scenario",
            f"Scenario: if the rupee {word} {abs(s['pkr_move_pct']):.0f}% against the basket, the estimated "
            f"effect on the stock is {sg(s['impact_pct'])}% (95% range {sg(s['low_pct'])}% to {sg(s['high_pct'])}%), "
            f"beyond the market's own move.",
        )
    if c.range90:
        g = c.range90
        cov = g.get("coverage_measured")
        parts = []
        for sc in g["scenarios"]:
            m = sc["pkr_move_pct"]
            what = ("if the rupee holds steady" if m == 0 else
                    f"if the rupee {'weakens' if m > 0 else 'strengthens'} {abs(m):.0f}%")
            parts.append(f"{what}, {sc['low_pct']:+.1f}% to {sc['high_pct']:+.1f}%")
        add(
            "G1", "scenario",
            f"{g['coverage_target']:.0%} ranges for the stock's return relative to the KSE-100 over the next "
            f"{g['horizon_days']} trading days: " + "; ".join(parts) + ". "
            + (f"In out-of-sample testing, ranges built this way contained the outcome {cov:.1%} of the time"
               f" ({g.get('coverage_scope', 'all stocks')}, {g.get('coverage_n')} stock-weeks)."
               if cov is not None else "")
            + " The ranges are wide because most of a stock's move is not caused by the rupee.",
        )
    if c.risk_pct is not None:
        add("X1", "impact", f"Stock volatility attributable to the rupee at current FX volatility: about {c.risk_pct:.1f}% a year.")
    card = c.card
    if card:
        ba, ic = card["bal_acc"], card["ic"]
        add(
            "Q1", "reliability",
            f"Walk-forward test {card['oos_period']} ({card['n']} stock-weeks, {card['n_stocks']} PSX stocks): "
            f"balanced accuracy of the FX stance against the 20-trading-day return relative to the KSE-100 "
            f"{ba['value']:.0%} versus {ba['chance']:.0%} for guessing (95% interval {ba['ci'][0]:.0%} to {ba['ci'][1]:.0%}); "
            f"rank correlation of the score with that return {ic['value']:+.3f} (95% interval {ic['ci'][0]:+.3f} to {ic['ci'][1]:+.3f}).",
        )
        cond = card.get("conditional")
        if cond:
            add(
                "Q2", "reliability",
                f"Out of sample, the estimated exposure got the direction of the stock's same-week reaction to a "
                f"rupee move larger than 0.5% right {cond['hit']:.0%} of the time ({cond['n']} stock-weeks; 50% is a coin flip).",
            )
        add(
            "Q3", "reliability",
            f"Measured reliability ({c.reliability['source']}): {c.reliability['value']:.0%} "
            f"of the way from guessing to perfect; this is the figure the confidence uses.",
        )
        rs = c.reliability.get("regime_skill")
        if rs:
            add(
                "Q4", "reliability",
                f"In past {c.reading.state.regime} periods the reading was {rs['value']:.0%} of the way from "
                f"guessing to perfect ({rs['n']} stock-weeks); shown for context only, not used in the confidence.",
            )
    else:
        add("Q1", "reliability", "No walk-forward evaluation file was found, so this agent's reliability is unmeasured and its confidence is set to 0.")
    for i, rk in enumerate(c.risks, 1):
        add(f"R{i}", "risk", rk)
    return F


def facts_hash(facts: list[dict], model_name: str) -> str:
    blob = json.dumps([[f["id"], f["text"]] for f in facts] + [PROMPT_VERSION, model_name])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- template
def template_report(c: FactContext, facts: list[dict]) -> ReportDraft:
    r, st, e, p = c.reading, c.reading.state, c.reading.exposure, c.profile
    ids = {f["id"] for f in facts}
    regime_txt = {STRESS: "The rupee is under stress", APPRECIATION: "The rupee is appreciating",
                  CALM: "The rupee is calm"}.get(st.regime, "The rupee regime is unknown")
    rel = c.reliability["value"]
    if c.card is None:
        caveat = (" This reading has not been back-tested yet, so its reliability is unmeasured and its "
                  "confidence is 0.")
    elif rel < LOW_RELIABILITY:
        caveat = (" In back-tests this FX reading had little or no measurable skill at explaining the next "
                  "month's relative return, so treat it as context about currency risk, not as a signal.")
    else:
        caveat = " Back-tests found some measurable skill for this reading."
    if e.gamma_market is not None:
        mk = ("moved up" if e.gamma_market > 0 else "moved down") + " relative to the market"
        hist = (f"Over {e.window_start} to {e.window_end} the stock {mk} when the rupee weakened "
                f"(market-implied exposure {sg(e.gamma_market)}, t-statistic {sg(e.t_market, 1)}); "
                f"combined with the company profile the exposure used is {sg(e.gamma)}.")
    else:
        hist = f"There is too little price history, so the exposure used ({sg(e.gamma)}) comes from the company profile."
    move = (f" {regime_txt} ({_move(st.chg_3m)} over 3 months against its basket), so the estimated FX effect "
            f"is {sg(r.impact_pct)}% and the FX stance is {STANCE_WORD[r.stance]}."
            if r.impact_pct is not None else f" The FX stance is {STANCE_WORD[r.stance]}.")
    summary = f"{c.ticker}: {hist}{move}{caveat}"
    findings, fcite = [], []
    for fid, txt in (
        ("E1", None), ("E2", None), ("I1", None), ("C2", None), ("E5", None),
    ):
        if fid in ids:
            f = next(x for x in facts if x["id"] == fid)
            findings.append(txt or f["text"])
            fcite.append([fid])
    risks = list(c.risks)
    if c.card is None:
        risks.append("The FX reading has not been back-tested yet; do not rely on it alone.")
    elif rel < LOW_RELIABILITY:
        risks.append("The FX reading has little measured out-of-sample skill; do not rely on it alone.")
    wc = ("A large rupee move (more than 2% in a month), new annual-report figures on foreign-currency revenue, "
          "costs or debt, or a change in the stock's measured sensitivity would change this view.")
    return ReportDraft(summary + DISCLAIMER, findings[:5], risks, wc, source="template",
                       citations={"key_findings": fcite[:5], "risks": []})


# --------------------------------------------------------------------------- verification
def verify(obj: dict, facts: list[dict], stance: Stance, reliability: float) -> list[str]:
    problems: list[str] = []
    ids = {f["id"] for f in facts}
    f_dates, f_nums = _numbers(" ".join(f["text"] for f in facts))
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
            if not isinstance(it, dict) or not isinstance(it.get("text"), str) or not it.get("facts"):
                problems.append(f'every item in "{key}" needs "text" and a non-empty "facts" list')
            elif not set(map(str, it["facts"])) <= ids:
                problems.append(f"unknown fact ids cited: {sorted(set(map(str, it['facts'])) - ids)}")
    if problems:
        return problems
    whole = " ".join([obj["summary"], obj["what_would_change_the_view"]]
                     + [it["text"] for k in ("key_findings", "risks") for it in obj[k]])
    dates, nums = _numbers(whole)
    bad = sorted(n for n in nums if n not in f_nums)
    if bad:
        problems.append(f"these numbers are not in the fact sheet (copy numbers exactly, no arithmetic): {bad}")
    if dates - f_dates:
        problems.append(f"dates not in the fact sheet: {sorted(dates - f_dates)}")
    m = BANNED.search(whole)
    if m:
        problems.append(f'forbidden forecasting/advice wording: "{m.group(0)}"')
    if reliability < LOW_RELIABILITY and not any(w in whole.lower() for w in CAVEAT_WORDS):
        problems.append("the summary must say plainly that this FX reading has weak/limited measured reliability (see Q facts)")
    return problems


SYSTEM = (
    "You are the report writer for MARS, a decision-support tool for investors in the Pakistan Stock "
    "Exchange. You turn a numbered FACT SHEET about a company's exposure to the Pakistani rupee into a "
    "short plain-English FX impact report for a non-expert.\n"
    "Rules:\n"
    "1. Use ONLY the facts given. No outside knowledge; never invent numbers, dates, causes or news.\n"
    "2. Copy every number exactly as written in the facts. Do no arithmetic and no unit conversion.\n"
    "3. For every key finding and risk, list the ids of the facts that support it.\n"
    "4. 'Rupee weakens' means more rupees per dollar. Describe past behaviour and scenarios; never predict "
    "('will rise') and never give instructions ('you should buy').\n"
    "5. Be honest about limits: if the reliability facts show weak or limited skill, say so plainly in the summary.\n"
    "6. Return ONLY one JSON object, no markdown."
)
SCHEMA = (
    '{"stance": "<copy the REQUIRED STANCE>",\n'
    ' "summary": "2-4 sentences: how the stock has reacted to the rupee, what the current rupee move implies, how far to trust it",\n'
    ' "key_findings": [{"text": "one sentence", "facts": ["E1", "S2"]}],   // 3-5 items\n'
    ' "risks": [{"text": "one sentence", "facts": ["R1"]}],               // 2-4 items\n'
    ' "what_would_change_the_view": "1-2 sentences"}'
)


def build_prompt(ticker: str, stance: Stance, facts: list[dict]) -> str:
    lines = "\n".join(f"{f['id']}: {f['text']}" for f in facts)
    return (f"TICKER: {ticker}\nREQUIRED STANCE (copy exactly): {stance.value}\n\nFACT SHEET\n{lines}\n"
            f"\nReturn a JSON object with exactly this shape:\n{SCHEMA}")


async def llm_report(c: FactContext, facts: list[dict]) -> ReportDraft:
    prompt = build_prompt(c.ticker, c.reading.stance, facts)
    problems: list[str] = []
    last_err = ""
    for attempt in (1, 2):
        user = prompt if not problems else (
            prompt + "\n\nYour previous answer was rejected for these problems:\n- " + "\n- ".join(problems)
            + "\nFix them and return the full JSON again.")
        raw = await llm.complete_json(user, SYSTEM, max_tokens=900)
        try:
            obj = _parse(raw)
        except (json.JSONDecodeError, ValueError) as exc:
            problems, last_err = [f"output was not valid JSON ({exc})"], "invalid JSON"
            continue
        problems = verify(obj, facts, c.reading.stance, c.reliability["value"])
        if not problems:
            return ReportDraft(
                summary=obj["summary"].strip() + DISCLAIMER,
                key_findings=[i["text"].strip() for i in obj["key_findings"]],
                risks=[i["text"].strip() for i in obj["risks"]],
                what_would_change=obj["what_would_change_the_view"].strip(),
                source="ollama" if llm.get_settings().llm_provider == "ollama" else "llm",
                llm_model=llm.active_model(), verified=True, attempts=attempt,
                citations={"key_findings": [[str(x) for x in i["facts"]] for i in obj["key_findings"]],
                           "risks": [[str(x) for x in i["facts"]] for i in obj["risks"]]},
            )
        last_err = "; ".join(problems)
    raise llm.LLMUnavailable(f"LLM output failed verification twice: {last_err}")


# --------------------------------------------------------------------------- cache
_inflight: dict[str, asyncio.Task] = {}


def _cache_path(c: FactContext, key: str):
    return CACHE_DIR / f"{c.ticker}_{c.reading.as_of.date()}_{key}.json"


def _read_cache(c: FactContext, key: str) -> ReportDraft | None:
    p = _cache_path(c, key)
    try:
        if p.exists():
            d = ReportDraft(**json.loads(p.read_text(encoding="utf-8")))
            d.cached, d.pending = True, False
            return d
    except Exception:  # noqa: BLE001
        log.warning("ignoring unreadable FX report cache %s", p)
    return None


def _write_cache(c: FactContext, key: str, d: ReportDraft) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(c, key).write_text(json.dumps(d.__dict__, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("could not write FX report cache: %s", exc)


async def _generate_once(c: FactContext, facts: list[dict], key: str) -> ReportDraft:
    task = _inflight.get(key)
    if task is None:
        task = asyncio.create_task(llm_report(c, facts))
        _inflight[key] = task
        task.add_done_callback(lambda _t: _inflight.pop(key, None))
    return await asyncio.shield(task)


async def make_report(c: FactContext, facts: list[dict], mode: str) -> ReportDraft:
    """mode: template | auto | llm | refresh  (same meaning as the technical agent)."""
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
    except Exception as exc:  # noqa: BLE001
        log.warning("FX LLM report failed for %s: %s", c.ticker, exc)
        draft.notes.append(f"LLM report unavailable ({exc}). Showing the template text instead.")
        return draft
    _write_cache(c, key, out)
    return out


# --------------------------------------------------------------------------- evidence
def evidence_from_facts(facts: list[dict], draft: ReportDraft, as_of: pd.Timestamp) -> list[Evidence]:
    cited = [i for lst in draft.citations.get("key_findings", []) + draft.citations.get("risks", []) for i in lst]
    want = ["S2", "E1", "E3", "I1"] + cited + ["Q1"]
    by_id = {f["id"]: f for f in facts}
    seen, out = set(), []
    for fid in want:
        f = by_id.get(fid)
        if not f or fid in seen or f["kind"] == "risk":
            continue
        seen.add(fid)
        kind = f["kind"]
        src, stype, url = {
            "state": (FX_SOURCE, "fx_feed", FX_SOURCE_URL),
            "data": (FX_SOURCE if fid == "D1" else PRICE_SOURCE, "fx_feed" if fid == "D1" else "price_data",
                     FX_SOURCE_URL if fid == "D1" else None),
            "reliability": (CARD_SOURCE, "model", None),
        }.get(kind, (PROFILE_SOURCE if fid == "E2" else MODEL_SOURCE, "model", None))
        out.append(Evidence(claim=f["text"].rstrip("."), source_name=src, source_url=url,
                            source_type=stype, excerpt=f"fact {fid}, as of {as_of.date()}"))
        if len(out) >= 8:
            break
    return out
