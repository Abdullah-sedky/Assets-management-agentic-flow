"""WealthGuard control room (Streamlit).

Run from the repo root:

    streamlit run src/wealth_investor/app/streamlit_app.py

Four pages:
    Run the agents   say what you want, get a checked plan
    My portfolio     what you own and the limits the Safety Guard enforces
    Market data      what the data agents are collecting (read-only)
    Tests            run the project's automated tests

Nothing here places a trade. The pipeline is the existing orchestrator.
"""

from __future__ import annotations

import html
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from wealth_investor.agents.decision_agent import (  # noqa: E402
    PortfolioState,
    RiskLevel,
    UserProfile,
    parse_goal,
)
from wealth_investor.agents.decision_agent.explanations import money  # noqa: E402
from wealth_investor.agents.decision_agent.goal_parser import (  # noqa: E402
    DEFAULT_ASSET_SHARE,
    DEFAULT_STOP_LOSS,
    DEFAULT_TRANSACTION_SHARE,
)
from wealth_investor.agents.decision_agent_ext.llm import (  # noqa: E402
    answer_question,
    decision_llm,
    template_explanation,
)
from wealth_investor.common import llm_client  # noqa: E402
from wealth_investor.common.config import (  # noqa: E402
    DATABASE_PATH,
    STALE_AFTER_HOURS,
    SYMBOLS,
    load_env,
)
from wealth_investor.orchestrator import apply_update, run_pipeline  # noqa: E402


# ------------------------------------------------------------------ constants

DISCLAIMER = "Educational demo, not financial advice. Nothing is bought or sold."
SAVINGS_SYMBOL = "SAVINGS"

NAMES = {
    "SPY": "S&P 500",
    "QQQ": "Nasdaq 100",
    "VNQ": "Real estate",
    "GLD": "Gold",
    "AAPL": "Apple",
}

CATEGORY_LABEL = {
    "stocks": "Stocks and index funds (SPY, QQQ, AAPL)",
    "property_funds": "Property funds (VNQ)",
    "commodities": "Commodities (GLD)",
    "savings": "Bank savings",
}
CATEGORY_SHORT = {
    "stocks": "stocks",
    "property_funds": "property funds",
    "commodities": "commodities",
    "savings": "bank savings",
}
CATEGORIES = list(CATEGORY_LABEL)
DEFAULT_ALLOWED = ["stocks", "property_funds", "savings"]

CHART_COLORS = ["#2c6e9b", "#b8860b", "#2e8b68", "#7a5c8a", "#44545f"]
COMPOSITION_COLORS = {
    "Cash": "#9aa7ae",
    "Savings": "#2c6e9b",
    "SPY": "#44545f",
    "QQQ": "#b8860b",
    "VNQ": "#2e8b68",
    "GLD": "#c4b07a",
    "AAPL": "#7a5c8a",
}

PRESETS = {
    "Fresh start": {
        "cash": 100_000.0, "savings": 0.0, "hold": {}, "peak": None,
        "note": "$100,000 in cash and nothing invested. The normal first run.",
    },
    "Already invested": {
        "cash": 20_000.0, "savings": 20_000.0,
        "hold": {"SPY": 30_000.0, "VNQ": 20_000.0, "AAPL": 10_000.0}, "peak": None,
        "note": "Money spread across cash, savings and three funds. Shows how the plan adjusts what you already own.",
    },
    "Drawdown drill": {
        "cash": 0.0, "savings": 0.0,
        "hold": {"SPY": 40_000.0, "QQQ": 20_000.0, "VNQ": 28_000.0}, "peak": 100_000.0,
        "note": "Worth $88,000 after a fall from a $100,000 peak. The Safety Guard should halt all trading.",
    },
    "Too concentrated": {
        "cash": 40_000.0, "savings": 0.0, "hold": {"SPY": 60_000.0}, "peak": None,
        "note": "60% of the money sits in SPY, above the 40% limit. The plan should sell some of it.",
    },
}

EXAMPLES = [
    ("Growth, limited loss", "I want growth but can't lose more than 10%"),
    ("Play it safe", "I want to protect my savings and keep risk low"),
    ("Go for growth", "I want maximum growth and can accept a 20% drop"),
]

RULE_NAMES = {
    "STOP_LOSS_HALT": "Stop-loss reached",
    "ASSET_NOT_ALLOWED": "Asset type not allowed",
    "TRANSACTION_LIMIT": "Trade too large",
    "ASSET_SHARE_LIMIT": "Too much in one asset",
    "INSUFFICIENT_BALANCE": "Not enough money",
}

STEP_NAMES = {"BUY": "Buy", "SELL": "Sell", "MOVE_TO_SAVINGS": "Move to savings", "NO_ACTION": "No action"}

TEST_SUITES = {
    "All tests": "tests",
    "Data agent": "tests/unit/data_agent",
    "Fundamental and social data": "tests/unit/data_agents",
    "Analysis agent": "tests/unit/analysis_agent",
    "Decision agent": "tests/unit/decision_agent",
    "Decision extensions": "tests/unit/decision_agent_ext",
    "Safety Guard": "tests/unit/safety_guard",
    "Bull and bear debate": "tests/unit/research",
    "Pipeline": "tests/unit/pipeline",
    "Integration": "tests/integration",
}
TEST_NOTES = {
    "All tests": "Everything below, in one run. Takes the longest.",
    "Data agent": "Price bars, news scoring and bank-rate parsing.",
    "Fundamental and social data": "P/E, dividends and crowd mood, with the network mocked.",
    "Analysis agent": "The forecasting models and the risk numbers.",
    "Decision agent": "Scoring, allocation and the goal parser.",
    "Decision extensions": "Debate-aware planning, the recommendation and the language-model checks.",
    "Safety Guard": "The five rules, the stop-loss and the revision report.",
    "Bull and bear debate": "Arguments, rebuttals and the five-level rating.",
    "Pipeline": "The block, revise and re-check loop and a full round.",
    "Integration": "Analysis into decision, and the whole orchestrator.",
}


# ------------------------------------------------------------------ style

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@500;600;700&display=swap');
:root{--concrete:#e3e7e8;--plate:#f7f9f9;--ink:#1c2831;--steel:#44545f;--muted:#66767f;--line:#c3cbce;--signal:#f2b705;--stop:#c23b2a;--go:#2e8b68;--blue:#2c6e9b;--cond:'Barlow Condensed','Arial Narrow',sans-serif;--body:'Barlow','Segoe UI',system-ui,sans-serif}
.stApp{background:var(--concrete);color:var(--ink);font-family:var(--body)}
.stButton>button,textarea,input{font-family:var(--body)}
.block-container{max-width:1200px;padding-top:1.2rem;padding-bottom:3rem}
header[data-testid="stHeader"]{background:transparent}
#MainMenu,footer{visibility:hidden}

.wg-mast{display:flex;align-items:center;justify-content:space-between;gap:1rem;flex-wrap:wrap}
.wg-brand{display:flex;align-items:center;gap:.8rem}
.wg-mark{width:16px;height:36px;background:repeating-linear-gradient(-45deg,var(--signal) 0 5px,var(--ink) 5px 10px)}
.wg-name{font:700 2.1rem/1 var(--cond);letter-spacing:.01em}
.wg-sub{color:var(--muted);font-size:.95rem;margin-top:.2rem}
.wg-last{color:var(--steel)}
.wg-last b{font:700 1.25rem var(--cond);margin-left:.3rem}

.wg-wire{background:var(--plate);border-top:5px solid var(--ink);padding:.9rem 1.2rem 1rem;margin:.9rem 0 1.4rem}
.wg-wire-title{font:600 1.3rem var(--cond)}
.wg-wire-text{color:var(--steel);font-size:1rem;margin-top:.1rem}
.wg-track{position:relative;height:16px;background:#d5dbdd;margin:1.1rem 0 .5rem}
.wg-used{position:absolute;left:0;top:0;bottom:0;background:var(--go);transition:width .4s ease}
.wg-used.warn{background:#c99700}
.wg-used.bad{background:var(--stop)}
.wg-halt{position:absolute;right:0;top:0;bottom:0;width:9%;background:repeating-linear-gradient(-45deg,var(--signal) 0 6px,var(--ink) 6px 12px)}
.wg-pin{position:absolute;top:-7px;width:4px;height:30px;background:var(--ink);transition:left .4s ease}
.wg-foot{display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;color:var(--steel);font-size:.92rem}
.wg-foot b{color:var(--ink);font-weight:600}

.wg-page{margin:.3rem 0 1.1rem}
.wg-h{font:600 2.3rem/1.05 var(--cond)}
.wg-lede{color:var(--steel);max-width:62ch;margin-top:.4rem;line-height:1.45}
.wg-ptitle{font:600 1.45rem/1.1 var(--cond);margin:0 0 .5rem}
.wg-hint{color:var(--muted);font-size:.92rem;margin:.2rem 0 .6rem;line-height:1.4}
.wg-facts{color:var(--steel);margin:.6rem 0 0;font-size:1rem}

div[class*="st-key-plate_"]{background:var(--plate);border-top:5px solid var(--ink);padding:1.1rem 1.3rem 1.3rem}
div[class*="st-key-plate_ask"]{border-top-color:var(--signal)}
div[class*="st-key-plate_market"]{border-top-color:var(--blue)}

.wg-tag{--c:#9aa7ae;position:relative;display:inline-block;min-width:190px;background:var(--plate);border-top:8px solid var(--c);padding:.9rem 1.3rem .8rem 2.9rem;font:700 1.9rem/1 var(--cond)}
.wg-tag::before{content:"";position:absolute;left:1rem;top:1.1rem;width:.8rem;height:.8rem;border-radius:50%;background:var(--concrete);border:2px solid var(--c)}
.wg-tag small{display:block;font:500 .95rem var(--body);color:var(--muted);margin-top:.35rem}
.wg-tag.ok{--c:var(--go)}
.wg-tag.bad{--c:var(--stop)}
.wg-tag.warn{--c:var(--signal)}

.wg-table{width:100%;border-collapse:collapse;background:var(--plate)}
.wg-table th{font:600 1.05rem var(--cond);color:var(--steel);text-align:left;padding:.6rem .8rem .45rem;border-bottom:2px solid var(--ink)}
.wg-table td{padding:.6rem .8rem;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums;vertical-align:baseline}
.wg-table .num{text-align:right}
.wg-board{border-top:5px solid var(--ink)}
.wg-board td{padding:.8rem .9rem}
.wg-board .sym{font:700 1.4rem var(--cond)}
.wg-board .nm{color:var(--muted);margin-left:.5rem}
.wg-board .px{font:600 1.8rem var(--cond)}
.wg-board .src{display:block;color:var(--muted);font-size:.8rem;text-align:right}
.wg-code{color:var(--muted);font-size:.85rem;margin-left:.4rem}
.up{color:var(--go)}
.down{color:var(--stop)}
.flat{color:var(--muted)}
.amber{color:#a87b00}

.wg-feeds{list-style:none;margin:0;padding:0}
.wg-feeds li{display:flex;gap:.7rem;align-items:flex-start;padding:.6rem 0;border-bottom:1px solid var(--line)}
.wg-dot{flex:none;width:.7rem;height:.7rem;margin-top:.45rem;border-radius:50%;background:#9aa7ae}
.wg-dot.ok{background:var(--go)}
.wg-dot.warn{background:var(--signal)}
.wg-dot.bad{background:var(--stop)}
.wg-feeds b{font:600 1.15rem var(--cond)}
.wg-feeds span{color:var(--steel);font-size:.95rem}

.wg-chain{display:grid;grid-template-columns:repeat(6,1fr);margin:.6rem 0 1.4rem}
.wg-step{border-top:5px solid var(--line);padding:.55rem .8rem .2rem 0}
.wg-step.done{border-top-color:var(--go)}
.wg-step.warn{border-top-color:var(--signal)}
.wg-step.fail{border-top-color:var(--stop)}
.wg-step b{display:block;font:600 1.15rem var(--cond)}
.wg-step span{color:var(--steel);font-size:.92rem}

.wg-limits{display:flex;flex-wrap:wrap;gap:.5rem;margin:.2rem 0 .7rem}
.wg-limit{background:#ecf0f1;border-left:4px solid var(--signal);padding:.35rem .75rem;font-size:.95rem}
.wg-limit b{font:600 1.1rem var(--cond);margin-right:.4rem}
.wg-plain{color:var(--steel);font-size:.95rem;margin:.2rem 0}

.wg-bar{display:flex;height:22px;background:#d5dbdd;margin:.3rem 0 .6rem}
.wg-seg{height:100%}
.wg-legend{display:flex;flex-wrap:wrap;gap:.3rem 1.1rem;color:var(--steel);font-size:.92rem;margin-bottom:1rem}
.wg-legend i{display:inline-block;width:.7rem;height:.7rem;margin-right:.4rem}

.wg-news{list-style:none;margin:0;padding:0}
.wg-news li{display:grid;grid-template-columns:4rem 3.4rem 1fr auto;gap:.8rem;padding:.65rem 0;border-bottom:1px solid var(--line);align-items:baseline}
.wg-news .sym{font:700 1.15rem var(--cond)}
.wg-news .mood{font-variant-numeric:tabular-nums;font-weight:600}
.wg-news a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--line)}
.wg-news a:hover{border-bottom-color:var(--ink)}
.wg-news .when{color:var(--muted);font-size:.85rem}
.wg-debate{font:700 1.5rem var(--cond)}
.wg-debate span{margin-left:.5rem}
.wg-foottxt{color:var(--muted);font-size:.88rem;margin-top:2.2rem;border-top:1px solid var(--line);padding-top:.8rem}

.stTabs [data-baseweb="tab-list"]{gap:1.8rem;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{padding:.5rem 0 .6rem;background:transparent;height:auto}
.stTabs [data-baseweb="tab"] p{font:600 1.4rem var(--cond);color:var(--steel)}
.stTabs [aria-selected="true"] p{color:var(--ink)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--ink);height:4px}
.stTabs [data-baseweb="tab-border"]{display:none}
.stTabs .stTabs [data-baseweb="tab"] p{font-size:1.15rem}

.stButton>button{border-radius:3px;border:2px solid var(--ink);background:transparent;color:var(--ink);padding:.35rem 1rem}
.stButton>button p{font:600 1.1rem var(--cond)}
.stButton>button:hover{background:var(--ink);color:var(--signal);border-color:var(--ink)}
.stButton>button[data-testid="stBaseButton-primary"]{background:var(--signal);color:var(--ink)}
.stButton>button[data-testid="stBaseButton-primary"]:hover{background:var(--ink);color:var(--signal)}
.stButton>button:disabled{opacity:.45}
[data-testid="stMetricLabel"] p{color:var(--steel);font-size:.95rem}
[data-testid="stMetricValue"]{font:600 2rem var(--cond);font-variant-numeric:tabular-nums}
[data-testid="stAlert"]{border-radius:0}
[data-testid="stExpander"] details{border-radius:0;border:1px solid var(--line);background:var(--plate)}
[data-testid="stExpander"] summary p{font-weight:600;color:var(--ink)}
[data-testid="stWidgetLabel"] p,label{color:var(--ink)}
[data-baseweb="input"],[data-baseweb="select"]>div,[data-baseweb="textarea"]{background:#fff;border-color:var(--line)}
textarea,input{color:var(--ink)}

@media (max-width:900px){.wg-chain{grid-template-columns:repeat(2,1fr)}.wg-news li{grid-template-columns:3.5rem 3rem 1fr}.wg-news .when{display:none}}
@media (prefers-reduced-motion:reduce){.wg-used,.wg-pin{transition:none}}
"""


# ------------------------------------------------------------------ small helpers

def esc(value) -> str:
    return html.escape(str(value), quote=True)


def md(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def plain(text: str) -> str:
    """Stop dollar amounts from being read as maths by the markdown renderer."""
    return str(text).replace("$", "\\$")


def _count(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _age_minutes(stamp) -> float | None:
    try:
        then = pd.to_datetime(stamp, utc=True)
        minutes = (pd.Timestamp.now(tz="UTC") - then).total_seconds() / 60
    except Exception:
        return None
    return None if pd.isna(minutes) else float(minutes)


def _ago(minutes: float | None) -> str:
    if minutes is None:
        return "at an unknown time"
    if minutes < 1:
        return "just now"
    if minutes < 90:
        return f"{int(minutes)} min ago"
    if minutes < 48 * 60:
        return f"{minutes / 60:.0f} h ago"
    return f"{minutes / 1440:.0f} days ago"


def _page_head(title: str, text: str) -> None:
    md(f'<div class="wg-page"><div class="wg-h">{esc(title)}</div><div class="wg-lede">{esc(text)}</div></div>')


def _ptitle(text: str) -> None:
    md(f'<div class="wg-ptitle">{esc(text)}</div>')


def _hint(text: str) -> None:
    md(f'<div class="wg-hint">{esc(text)}</div>')


# ------------------------------------------------------------------ portfolio state

def _total_value() -> float:
    s = st.session_state
    return float(s.v_cash + s.v_savings + sum(s[f"v_hold_{sym}"] for sym in SYMBOLS))


def _peak_value() -> float:
    s = st.session_state
    total = _total_value()
    return total if s.v_peak_auto else max(float(s.v_peak), total)


def _risk_default(table: dict, level: str) -> int:
    return int(round(table[RiskLevel(level)] * 100))


def _apply_preset(name: str) -> None:
    s = st.session_state
    preset = PRESETS[name]
    s.v_cash = float(preset["cash"])
    s.v_savings = float(preset["savings"])
    for sym in SYMBOLS:
        s[f"v_hold_{sym}"] = float(preset["hold"].get(sym, 0.0))
    total = _total_value()
    s.v_halted = False
    if preset["peak"] is None:
        s.v_peak_auto = True
        s.v_peak = float(total)
    else:
        s.v_peak_auto = False
        s.v_peak = float(preset["peak"])
    s.v_risk = "moderate"
    s.v_share = _risk_default(DEFAULT_ASSET_SHARE, "moderate")
    s.v_stop = _risk_default(DEFAULT_STOP_LOSS, "moderate")
    s.v_tx = max(1.0, round(total * DEFAULT_TRANSACTION_SHARE, 2))
    s.v_allowed = list(DEFAULT_ALLOWED)
    if "d_goal" in s:
        s.last_goal = s.d_goal.strip()


def _on_risk_change() -> None:
    s = st.session_state
    s.v_share = _risk_default(DEFAULT_ASSET_SHARE, s.v_risk)
    s.v_stop = _risk_default(DEFAULT_STOP_LOSS, s.v_risk)


def _load_profile(profile: UserProfile) -> None:
    """Copy a profile into the My portfolio controls (call only from callbacks)."""
    s = st.session_state
    s.v_risk = profile.risk_level.value
    s.v_share = max(5, min(100, int(round(profile.max_asset_share * 100))))
    s.v_stop = max(1, min(50, int(round(profile.stop_loss * 100))))
    s.v_tx = max(1.0, float(profile.max_per_transaction))
    allowed = [c for c in profile.allowed_categories if c in CATEGORIES]
    s.v_allowed = allowed or list(DEFAULT_ALLOWED)


def _build_profile() -> UserProfile:
    s = st.session_state
    return UserProfile(
        balance=_total_value(),
        risk_level=RiskLevel(s.v_risk),
        max_per_transaction=float(s.v_tx),
        max_asset_share=s.v_share / 100,
        stop_loss=s.v_stop / 100,
        allowed_categories=list(s.v_allowed),
        goal=s.d_goal.strip(),
    )


def _build_portfolio() -> PortfolioState:
    s = st.session_state
    holdings = {sym: float(s[f"v_hold_{sym}"]) for sym in SYMBOLS if s[f"v_hold_{sym}"] > 0}
    return PortfolioState(
        cash=float(s.v_cash),
        savings=float(s.v_savings),
        holdings=holdings,
        trading_halted=bool(s.v_halted),
    )


def _problems() -> list[str]:
    s = st.session_state
    found = []
    if _total_value() <= 0:
        found.append("Your portfolio is empty. Add some money on the My portfolio page.")
    if not s.v_allowed:
        found.append("No asset types are allowed. Pick at least one on the My portfolio page.")
    return found


def _init_state() -> None:
    s = st.session_state
    if "v_cash" not in s:
        _apply_preset("Fresh start")
    s.setdefault("d_goal", "I want growth but can't lose more than 10%")
    s.setdefault("last_goal", s.d_goal.strip())
    s.setdefault("d_llm", llm_client.available())
    s.setdefault("d_offline", False)
    s.setdefault("out", None)
    s.setdefault("profile_used", None)
    s.setdefault("chat", [])
    s.setdefault("pending", None)
    s.setdefault("notice", None)
    s.setdefault("queued", False)
    s.setdefault("run_error", None)
    s.setdefault("wire_tick", 0)
    s.setdefault("wire_window", "6 months")
    s.setdefault("wire_symbol", SYMBOLS[0])
    s.setdefault("wire_detail", False)
    s.setdefault("bench_suite", "All tests")
    s.setdefault("bench_explain", True)
    s.setdefault("bench", None)


# ------------------------------------------------------------------ callbacks

def _set_goal(text: str) -> None:
    st.session_state.d_goal = text


def _interpret(goal: str) -> None:
    s = st.session_state
    llm = None
    if s.d_llm:
        try:
            llm = decision_llm()
        except Exception:
            llm = None
    try:
        profile = parse_goal(
            goal,
            max(_total_value(), 1.0),
            llm=llm,
            allowed_categories=list(s.v_allowed) or None,
        )
    except Exception as error:
        s.notice = ("error", f"Could not turn that sentence into limits: {error}")
        return
    _load_profile(profile)
    s.last_goal = goal
    how = "with the language model" if llm is not None else "with simple keyword rules"
    s.notice = ("ok", f"Your limits were filled in from the sentence ({how}). You can check them on My portfolio.")


def _on_preview() -> None:
    goal = st.session_state.d_goal.strip()
    if not goal:
        st.session_state.notice = ("warn", "Write a sentence first.")
        return
    _interpret(goal)


def _on_run() -> None:
    s = st.session_state
    goal = s.d_goal.strip()
    # A new sentence replaces the limits before the run; an unchanged one does not.
    if goal and goal != s.last_goal:
        _interpret(goal)
    s.queued = True


def _queue_update(update: dict) -> None:
    s = st.session_state
    base = s.profile_used or _build_profile()
    _load_profile(apply_update(base, update))
    s.last_goal = s.d_goal.strip()
    s.pending = None
    s.queued = True


def _decline_pending() -> None:
    s = st.session_state
    s.chat = s.chat + [{"role": "agent", "text": "Okay, I kept the current plan."}]
    s.pending = None


def _bump_wire() -> None:
    st.session_state.wire_tick += 1


# ------------------------------------------------------------------ header and stop-loss line

def _masthead() -> None:
    out = st.session_state.out
    last = ""
    if out is not None:
        cls = {"APPROVED": "up", "BLOCKED": "down", "HALTED": "down"}.get(out.guard_status, "amber")
        last = f'<div class="wg-last">Last run<b class="{cls}">{esc(out.guard_status.title())}</b></div>'
    md(
        '<div class="wg-mast"><div class="wg-brand"><div class="wg-mark"></div><div>'
        '<div class="wg-name">WealthGuard</div>'
        '<div class="wg-sub">Plans for your money, checked against your own limits.</div>'
        f'</div></div>{last}</div>'
    )


def _tripwire() -> None:
    s = st.session_state
    total = _total_value()
    peak = _peak_value()
    stop = s.v_stop / 100
    drop = 0.0 if peak <= 0 else max(0.0, (peak - total) / peak)
    ratio = drop / stop if stop > 0 else 0.0
    flagged = bool(s.v_halted)
    pos = min(ratio, 1.0) * 91.0
    state = "bad" if (ratio >= 1.0 or flagged) else ("warn" if ratio >= 0.5 else "")
    halt_at = peak * (1 - stop)

    if flagged:
        text = "Trading is switched off. The halted flag is on for your portfolio."
    elif ratio >= 1.0:
        text = (f"Your portfolio is down {drop:.1%} from its peak, past your {s.v_stop}% stop-loss. "
                "The Safety Guard will stop all trading.")
    else:
        text = (f"If your portfolio falls to {money(halt_at)}, all trading stops. "
                f"That is {s.v_stop}% below its peak of {money(peak)}.")

    now_text = "at its peak" if drop == 0 else f"{drop:.1%} below its peak"
    md(
        '<div class="wg-wire">'
        '<div class="wg-wire-title">Stop-loss line</div>'
        f'<div class="wg-wire-text">{esc(text)}</div>'
        '<div class="wg-track">'
        f'<div class="wg-used {state}" style="width:{pos:.2f}%"></div>'
        '<div class="wg-halt"></div>'
        f'<div class="wg-pin" style="left:calc({pos:.2f}% - 2px)"></div>'
        '</div>'
        '<div class="wg-foot">'
        f'<span>Peak <b>{esc(money(peak))}</b></span>'
        f'<span>Now <b>{esc(money(total))}</b>, {esc(now_text)}</span>'
        f'<span>Stops at <b>{esc(money(halt_at))}</b></span>'
        '</div></div>'
    )


# ------------------------------------------------------------------ market data

def _q(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    try:
        return pd.read_sql_query(sql, conn, params=params)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=10, show_spinner=False)
def _snapshot(db: str, tick: int) -> dict:
    keys = ("beats", "bars", "daily", "news", "social", "fund", "heads", "rates")
    empty = {key: pd.DataFrame() for key in keys}
    path = Path(db)
    if not path.is_file():
        return {**empty, "db": False}
    try:
        conn = sqlite3.connect(path, timeout=5)
    except sqlite3.Error:
        return {**empty, "db": False}

    now = datetime.now(timezone.utc)
    since_news = (now - timedelta(days=3)).strftime("%Y-%m-%d")
    since_daily = (now - timedelta(days=420)).strftime("%Y-%m-%d")
    try:
        data = {
            "beats": _q(conn, "SELECT agent, MAX(beat_at) AS beat_at, status FROM agent_heartbeats GROUP BY agent"),
            "bars": _q(conn, """
                SELECT b.symbol, b.close AS last, b.window_end AS at
                FROM market_bars b
                JOIN (SELECT symbol, MAX(window_end) AS m FROM market_bars
                      WHERE interval_seconds = 60 GROUP BY symbol) x
                  ON x.symbol = b.symbol AND x.m = b.window_end
                WHERE b.interval_seconds = 60"""),
            "daily": _q(conn, """
                SELECT date, symbol, close, adjusted_close, daily_return
                FROM daily_history WHERE date >= ? ORDER BY symbol, date""", (since_daily,)),
            "news": _q(conn, """
                SELECT symbol, AVG(sentiment_score) AS mood, COUNT(*) AS n
                FROM financial_news WHERE published_at >= ? GROUP BY symbol""", (since_news,)),
            "social": _q(conn, """
                SELECT s.symbol, s.score, s.source FROM social_sentiment s
                JOIN (SELECT symbol, MAX(fetched_at) AS m FROM social_sentiment GROUP BY symbol) l
                  ON s.symbol = l.symbol AND s.fetched_at = l.m"""),
            "fund": _q(conn, """
                SELECT f.symbol, f.trailing_pe, f.dividend_yield FROM fundamentals f
                JOIN (SELECT symbol, MAX(fetched_at) AS m FROM fundamentals GROUP BY symbol) l
                  ON f.symbol = l.symbol AND f.fetched_at = l.m"""),
            "heads": _q(conn, """
                SELECT symbol, headline, source, url, published_at, sentiment_label, sentiment_score
                FROM financial_news ORDER BY published_at DESC LIMIT 12"""),
            "rates": _q(conn, """
                SELECT bank_name, product_name, annual_rate, minimum_balance, maximum_balance
                FROM bank_savings_rates ORDER BY minimum_balance"""),
        }
    finally:
        conn.close()
    return {**data, "db": True}


@st.cache_data(ttl=10, show_spinner=False)
def _intraday(db: str, symbol: str, tick: int) -> pd.DataFrame:
    path = Path(db)
    if not path.is_file():
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(path, timeout=5)
    except sqlite3.Error:
        return pd.DataFrame()
    try:
        frame = _q(conn, """
            SELECT window_end, close FROM market_bars
            WHERE symbol = ? AND interval_seconds = 60
            ORDER BY window_end DESC LIMIT 240""", (symbol,))
    finally:
        conn.close()
    return frame.iloc[::-1].reset_index(drop=True)


def _quotes(snap: dict) -> list[dict]:
    bars = snap["bars"].drop_duplicates("symbol").set_index("symbol") if not snap["bars"].empty else None
    daily = snap["daily"]
    rows = []
    for sym in SYMBOLS:
        closes = daily[daily["symbol"] == sym]["close"].tolist() if not daily.empty else []
        last, prev, tag = None, None, "daily close"
        if bars is not None and sym in bars.index:
            age = _age_minutes(bars.loc[sym, "at"])
            last = float(bars.loc[sym, "last"])
            prev = closes[-1] if closes else None
            tag = "live" if (age is not None and age <= 10) else "last bar"
        elif closes:
            last = float(closes[-1])
            prev = closes[-2] if len(closes) > 1 else None
        change = None if (last is None or not prev) else last / prev - 1
        rows.append({"symbol": sym, "last": last, "change": change, "tag": tag})
    return rows


def _mood_cell(value) -> str:
    if value is None or pd.isna(value):
        return '<td class="num flat">none</td>'
    cls = "up" if value > 0.05 else ("down" if value < -0.05 else "flat")
    return f'<td class="num {cls}">{float(value):+.2f}</td>'


def _board_html(snap: dict, detail: bool) -> str:
    news = {r.symbol: (r.mood, int(r.n)) for r in snap["news"].itertuples()} if not snap["news"].empty else {}
    social = {r.symbol: float(r.score) for r in snap["social"].drop_duplicates("symbol").itertuples()} if not snap["social"].empty else {}
    fund = {r.symbol: (r.trailing_pe, r.dividend_yield) for r in snap["fund"].drop_duplicates("symbol").itertuples()} if not snap["fund"].empty else {}

    rows = []
    for q in _quotes(snap):
        sym = q["symbol"]
        if q["last"] is None:
            price = '<span class="px flat">no data</span>'
            delta = '<td class="num flat">none</td>'
        else:
            price = f'<span class="px">{q["last"]:,.2f}</span><span class="src">{esc(q["tag"])}</span>'
            change = q["change"]
            if change is None:
                delta = '<td class="num flat">none</td>'
            else:
                arrow = "▲" if change > 0 else ("▼" if change < 0 else "–")
                cls = "up" if change > 0 else ("down" if change < 0 else "flat")
                delta = f'<td class="num {cls}">{arrow} {abs(change):.2%}</td>'
        mood, count = news.get(sym, (None, 0))
        news_cell = _mood_cell(mood).replace("</td>", f' <span class="wg-code">({count})</span></td>') if count else _mood_cell(None)
        cells = [
            f'<td><span class="sym">{esc(sym)}</span><span class="nm">{esc(NAMES.get(sym, ""))}</span></td>',
            f'<td class="num">{price}</td>',
            delta,
            news_cell,
        ]
        if detail:
            pe, dividend = fund.get(sym, (None, None))
            pe_text = f"{float(pe):.1f}" if pe is not None and pd.notna(pe) else "n/a"
            div_text = f"{float(dividend):.2%}" if dividend is not None and pd.notna(dividend) else "n/a"
            cells += [_mood_cell(social.get(sym)), f'<td class="num">{pe_text}</td>', f'<td class="num">{div_text}</td>']
        rows.append("<tr>" + "".join(cells) + "</tr>")

    heads = ["Asset", "Price (USD)", "Change", "News mood"]
    if detail:
        heads += ["Crowd mood", "P/E", "Dividend yield"]
    head = "<tr>" + "".join(
        f'<th>{h}</th>' if i == 0 else f'<th class="num">{h}</th>' for i, h in enumerate(heads)
    ) + "</tr>"
    return f'<table class="wg-table wg-board"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def _feeds_html(beats_df: pd.DataFrame) -> str:
    beats = {r.agent: (r.beat_at, r.status) for r in beats_df.itertuples()} if not beats_df.empty else {}
    labels = {
        "technical": ("Technical agent", "Live trades and one-minute price bars."),
        "fundamental": ("Fundamental agent", "P/E, dividends and bank savings rates."),
        "social": ("Social agent", "Crowd mood on each asset."),
    }
    items = []
    for name, limit in STALE_AFTER_HOURS.items():
        title, what = labels.get(name, (name.title(), ""))
        row = beats.get(name)
        if row is None:
            cls, text = "off", "Has not reported yet."
        else:
            age = _age_minutes(row[0])
            if row[1] != "ok":
                cls, text = "bad", f"Status {row[1]}, {_ago(age)}."
            elif age is not None and age > limit * 60:
                cls, text = "warn", f"Running late, last report {_ago(age)}."
            else:
                cls, text = "ok", f"Reporting, last report {_ago(age)}."
        items.append(f'<li><i class="wg-dot {cls}"></i><div><b>{esc(title)}</b><br><span>{esc(what)} {esc(text)}</span></div></li>')
    return f'<ul class="wg-feeds">{"".join(items)}</ul>'


def _savings_benchmark(rates: pd.DataFrame, total: float):
    if rates.empty:
        return None
    fits = rates[(rates["minimum_balance"] <= total)
                 & (rates["maximum_balance"].isna() | (total < rates["maximum_balance"]))]
    row = fits.iloc[-1] if not fits.empty else rates.iloc[-1]
    return float(row["annual_rate"]), f'{row["bank_name"]}, {row["product_name"]}'


def _history_frame(snap: dict, window: str):
    daily = snap["daily"]
    if daily.empty:
        return None
    pivot = daily.pivot(index="date", columns="symbol", values="adjusted_close")
    rows = {"3 months": 63, "6 months": 126, "1 year": 252}[window]
    pivot = pivot.tail(rows).dropna(axis=1, how="all")
    if pivot.empty:
        return None
    rebased = pivot.apply(lambda col: col / col.dropna().iloc[0] * 100)
    rebased.index = pd.to_datetime(rebased.index)
    return rebased


def _headlines_html(frame: pd.DataFrame) -> str:
    items = []
    for r in frame.itertuples():
        cls = {"positive": "up", "negative": "down"}.get(str(r.sentiment_label), "flat")
        url = str(r.url or "")
        head = esc(r.headline)
        link = (f'<a href="{esc(url)}" target="_blank" rel="noopener noreferrer">{head}</a>'
                if url.startswith(("http://", "https://")) else head)
        when = esc(str(r.published_at)[:16].replace("T", " "))
        items.append(
            f'<li><span class="sym">{esc(r.symbol)}</span>'
            f'<span class="mood {cls}">{float(r.sentiment_score):+.2f}</span>'
            f'<span>{link}</span><span class="when">{when}</span></li>'
        )
    return f'<ul class="wg-news">{"".join(items)}</ul>'


def _page_market() -> None:
    s = st.session_state
    _page_head(
        "Market data",
        "What the data agents are collecting right now. This page only reads; it never changes anything.",
    )
    snap = _snapshot(str(DATABASE_PATH), s.wire_tick)

    top = st.columns([3, 1])
    top[0].caption(f"Updated {datetime.now(timezone.utc):%H:%M:%S} UTC.")
    top[1].button("Refresh data", key="wire_refresh", on_click=_bump_wire, width="stretch")

    if not snap["db"]:
        st.info(
            "There is no market database yet. Start the data agents in a terminal with "
            "`python -m wealth_investor.data_agents.runner`. You can still run the agents on the "
            "Run the agents page with cached prices."
        )
        return

    st.toggle("Show more detail (crowd mood, P/E, dividend yield)", key="wire_detail")
    md(_board_html(snap, bool(s.wire_detail)))
    st.caption("Change compares the latest price with the previous daily close. News mood runs from -1 (negative) to +1 (positive).")

    left, right = st.columns([1, 2])
    with left:
        with st.container(key="plate_market_feeds"):
            _ptitle("Who is reporting")
            md(_feeds_html(snap["beats"]))
            bench = _savings_benchmark(snap["rates"], _total_value())
            if bench is not None:
                st.metric("Savings rate to beat", f"{bench[0]:.2%}", help=bench[1])
            else:
                st.caption("No bank savings rate stored yet.")
    with right:
        with st.container(key="plate_market_history"):
            _ptitle("Price history, starting at 100")
            st.radio("Window", ["3 months", "6 months", "1 year"], key="wire_window", horizontal=True, label_visibility="collapsed")
            frame = _history_frame(snap, s.wire_window)
            if frame is None:
                st.info("No daily history stored yet. The first pipeline run downloads and caches it.")
            else:
                st.line_chart(frame, color=CHART_COLORS[: frame.shape[1]], height=290)

    with st.expander("Today's session, one-minute prices"):
        st.radio("Symbol", SYMBOLS, key="wire_symbol", horizontal=True, label_visibility="collapsed")
        bars = _intraday(str(DATABASE_PATH), s.wire_symbol, s.wire_tick)
        if bars.empty:
            st.info(f"No one-minute prices for {s.wire_symbol} yet. They appear while the US market is open and the technical agent is running.")
        else:
            bars["time"] = pd.to_datetime(bars["window_end"], utc=True, errors="coerce")
            st.line_chart(bars.dropna(subset=["time"]).set_index("time")["close"].rename(s.wire_symbol), color="#2c6e9b", height=220)

    with st.expander("Latest headlines"):
        if snap["heads"].empty:
            st.caption("No headlines stored yet.")
        else:
            md(_headlines_html(snap["heads"]))


# ------------------------------------------------------------------ my portfolio

def _positions() -> list[tuple[str, float]]:
    s = st.session_state
    rows = [("Cash", float(s.v_cash)), ("Savings", float(s.v_savings))]
    rows += [(sym, float(s[f"v_hold_{sym}"])) for sym in SYMBOLS]
    return [(name, value) for name, value in rows if value > 0]


def _composition_html(parts: list[tuple[str, float]], total: float) -> str:
    segments = "".join(
        f'<div class="wg-seg" title="{esc(name)}" style="width:{value / total * 100:.3f}%;'
        f'background:{COMPOSITION_COLORS.get(name, "#44545f")}"></div>'
        for name, value in parts
    )
    legend = "".join(
        f'<span><i style="background:{COMPOSITION_COLORS.get(name, "#44545f")}"></i>{esc(name)} {value / total:.0%}</span>'
        for name, value in parts
    )
    return f'<div class="wg-bar">{segments}</div><div class="wg-legend">{legend}</div>'


def _positions_html(parts: list[tuple[str, float]], total: float) -> str:
    share_limit = st.session_state.v_share
    rows = []
    for name, value in parts:
        share = value / total * 100
        if name == "Cash":
            verdict, cls = "Cash has no limit", "flat"
        elif share > share_limit + 1e-6:
            verdict, cls = f"Over your limit by {share - share_limit:.1f} points", "down"
        else:
            verdict, cls = "Within your limit", "up"
        rows.append(
            f'<tr><td>{esc(name)}</td><td class="num">{esc(money(value))}</td>'
            f'<td class="num">{share:.1f}%</td><td class="{cls}">{esc(verdict)}</td></tr>'
        )
    head = ('<tr><th>Position</th><th class="num">Amount</th><th class="num">Share of portfolio</th>'
            f'<th>Against your {share_limit}% limit</th></tr>')
    return f'<table class="wg-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>'


def _over_limit(parts: list[tuple[str, float]], total: float) -> list[str]:
    limit = st.session_state.v_share
    return [name for name, value in parts if name != "Cash" and value / total * 100 > limit + 1e-6]


def _page_portfolio() -> None:
    s = st.session_state
    _page_head(
        "My portfolio",
        "What you own and the limits you want the Safety Guard to enforce. Every run uses what you set here.",
    )

    with st.container(key="plate_try"):
        _ptitle("Start from an example")
        cols = st.columns(len(PRESETS))
        for col, (name, preset) in zip(cols, PRESETS.items()):
            col.button(name, key=f"preset_{name}", on_click=_apply_preset, args=(name,),
                       help=preset["note"], width="stretch")
        _hint("Loads example money and limits. Hover over a button to see what it tests. You can change everything afterwards.")

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(key="plate_holdings"):
            _ptitle("What you own")
            a, b = st.columns(2)
            a.number_input("Cash not yet invested (USD)", min_value=0.0, step=1000.0, format="%.2f", key="v_cash",
                           help="Money that is not placed anywhere yet. It earns nothing until the agents put it to work.")
            b.number_input("Already in bank savings (USD)", min_value=0.0, step=1000.0, format="%.2f", key="v_savings",
                           help="Money already in the bank savings account. It earns the bank's interest rate.")
            _hint("Money already invested, valued in USD today.")
            grid = st.columns(3)
            for i, sym in enumerate(SYMBOLS):
                grid[i % 3].number_input(f"{NAMES[sym]} ({sym}), USD", min_value=0.0, step=1000.0,
                                         format="%.2f", key=f"v_hold_{sym}")
            with st.expander("Stop-loss testing: peak value and halted flag"):
                _hint("The stop-loss counts the fall from the highest value your portfolio has reached. "
                      "Leave the peak on automatic unless you are testing a fall.")
                p1, p2 = st.columns(2)
                p1.toggle("Peak equals today's value", key="v_peak_auto")
                p2.number_input("Peak value (USD)", min_value=0.0, step=1000.0, format="%.2f", key="v_peak",
                                disabled=bool(s.v_peak_auto))
                st.toggle("Mark trading as halted", key="v_halted",
                          help="Pretends your portfolio has already hit its stop-loss. Every trade is refused.")

    with right:
        with st.container(key="plate_limits"):
            _ptitle("Your limits")
            st.radio("Risk appetite", ["conservative", "moderate", "aggressive"], key="v_risk",
                     horizontal=True, format_func=str.title, on_change=_on_risk_change,
                     help="How bold the agents may be. Picking one also resets the two sliders below to that level's usual values.")
            st.slider("Most you will hold in one asset (%)", 5, 100, key="v_share", step=1,
                      help="No single asset may be more than this share of your total money. Bank savings counts as one asset; cash does not.")
            st.slider("Stop-loss: stop all trading after a fall of (%)", 1, 50, key="v_stop", step=1,
                      help="Your emergency brake. If the portfolio falls this far from its peak, the Safety Guard refuses every trade.")
            st.number_input("Largest single trade (USD)", min_value=1.0, step=500.0, format="%.2f", key="v_tx",
                            help="No single buy or sell may be bigger than this. Moving money into savings is not limited.")
            st.multiselect("Asset types you allow", CATEGORIES, key="v_allowed", format_func=CATEGORY_LABEL.get,
                           help="The agents will only buy or save in these. Something you already own outside this list can still be sold.")

    with st.container(key="plate_reading"):
        _ptitle("How it adds up")
        total = _total_value()
        if total <= 0:
            st.warning("Add some money above to see how it is split.")
        else:
            parts = _positions()
            md(_composition_html(parts, total))
            over = _over_limit(parts, total)
            if over:
                st.warning(f"Above your {s.v_share}% limit: {', '.join(over)}. The next run sells some of it.")
            with st.expander("Show each position"):
                md(_positions_html(parts, total))


# ------------------------------------------------------------------ run the agents

def _limits_html() -> str:
    s = st.session_state
    allowed = ", ".join(CATEGORY_SHORT[c] for c in s.v_allowed) or "nothing"
    chips = [
        ("Risk", s.v_risk.title()),
        ("Largest trade", money(s.v_tx)),
        ("Most in one asset", f"{s.v_share}%"),
        ("Stop-loss", f"{s.v_stop}%"),
    ]
    chip_html = "".join(f'<span class="wg-limit"><b>{esc(k)}</b>{esc(v)}</span>' for k, v in chips)
    return (
        f'<div class="wg-limits">{chip_html}</div>'
        f'<div class="wg-plain">Allowed: {esc(allowed)}.</div>'
        f'<div class="wg-plain">Your portfolio is worth {esc(money(_total_value()))}; its peak is {esc(money(_peak_value()))}.</div>'
    )


def _execute() -> None:
    s = st.session_state
    try:
        profile = _build_profile()
        portfolio = _build_portfolio()
        peak = _peak_value()
        with st.spinner("The agents are working: data, analysis, debate, decision and safety check."):
            out = run_pipeline(
                profile,
                use_llm=bool(s.d_llm),
                portfolio=portfolio,
                peak_value=peak,
                offline=bool(s.d_offline),
                log=True,
            )
    except Exception as error:
        s.run_error = f"{type(error).__name__}: {error}"
        return
    s.run_error = None
    s.out = out
    s.profile_used = out.profile or profile
    s.chat = []
    s.pending = None


def _analyses(out) -> list:
    """Forecast rows, when this version of the pipeline returns them (HEAD no longer does)."""
    return list(getattr(out, "analyses", None) or [])


def _chain_html(out) -> str:
    names = ["Data", "Analysis", "Debate", "Decision", "Safety check", "Explanation"]
    if out is None:
        steps = [(n, "", "waits for you to run") for n in names]
    else:
        used_llm = out.explanation.strip() != template_explanation(out.fact_sheet).strip()
        guard_cls = {"APPROVED": "done", "BLOCKED": "fail", "HALTED": "fail"}.get(out.guard_status, "warn")
        steps = [
            ("Data", "warn" if out.warnings else "done",
             _count(len(out.warnings), "notice") if out.warnings else "feeds look fine"),
            ("Analysis", "done" if (_analyses(out) or out.debates) else "fail",
             f"{len(_analyses(out))} assets" if _analyses(out)
             else ("fed the debates" if out.debates else "nothing produced")),
            ("Debate", "done" if out.debates else "fail",
             _count(len(out.debates), "debate") if out.debates else "none held"),
            ("Decision", "done" if out.plan.status == "PROPOSED" else "warn",
             out.plan.status.replace("_", " ").lower()),
            ("Safety check", guard_cls, out.guard_status.lower()),
            ("Explanation", "done", "language model" if used_llm else "template text"),
        ]
    cells = "".join(f'<div class="wg-step {cls}"><b>{esc(n)}</b><span>{esc(t)}</span></div>' for n, cls, t in steps)
    return f'<div class="wg-chain">{cells}</div>'


def _asset_label(symbol) -> str:
    if not symbol:
        return "none"
    if symbol == SAVINGS_SYMBOL:
        return "Bank savings"
    return f"{NAMES.get(symbol, symbol)} ({symbol})"


def _step_name(action) -> str:
    if action.action.value == "SELL" and action.symbol == SAVINGS_SYMBOL:
        return "Take out of savings"
    return STEP_NAMES.get(action.action.value, action.action.value)


def _steps_frame(actions) -> pd.DataFrame:
    return pd.DataFrame([{
        "Step": _step_name(a),
        "Asset": _asset_label(a.symbol),
        "Amount": money(a.amount),
    } for a in actions])


def _actions_frame(actions) -> pd.DataFrame:
    return pd.DataFrame([{
        "Step": _step_name(a),
        "Asset": _asset_label(a.symbol),
        "Amount": money(a.amount),
        "Reason": a.reason,
    } for a in actions])


def _analysis_frame(analyses) -> pd.DataFrame:
    def opt(value, fmt):
        return "none" if value is None else format(value, fmt)

    return pd.DataFrame([{
        "Symbol": item.symbol,
        "Model": item.best_model,
        "Next day": f"{item.predicted_next_return:+.2%}",
        "Yearly": f"{item.expected_return:+.1%}",
        "Confidence": f"{item.confidence:.0%}",
        "Volatility": f"{item.annual_volatility:.1%}",
        "Max drawdown": f"{item.max_drawdown:.1%}",
        "Model error": f"{item.rmse:.2%}",
        "News": opt(item.news_sentiment, "+.2f"),
        "Social": opt(item.social_sentiment, "+.2f"),
        "Earnings yield": opt(item.earnings_yield, ".2%"),
        "Dividend yield": opt(item.dividend_yield, ".2%"),
    } for item in analyses])


def _rating_class(rating: str) -> str:
    return {"Buy": "up", "Overweight": "up", "Hold": "flat", "Underweight": "amber", "Sell": "down"}.get(rating, "flat")


def _tab_debate(out) -> None:
    st.write("Each asset gets a bull (for) and a bear (against) arguing over it. Scores add up the weight of each side's arguments, "
             "and the Decision Agent turns the result into a five-step rating.")
    if not out.debates:
        st.info("No debates in this run.")
        return
    cols = st.columns(len(out.debates))
    for col, debate in zip(cols, out.debates):
        with col:
            md(f'<div class="wg-debate">{esc(debate.symbol)}<span class="{_rating_class(debate.rating)}">{esc(debate.rating)}</span></div>')
            st.caption(f"{_count(debate.rounds_played, 'round')}, ended by {debate.ended_by.replace('_', ' ')}")
            a, b = st.columns(2)
            a.metric("Bull", f"{debate.bull_score:g}")
            b.metric("Bear", f"{debate.bear_score:g}")
    for debate in out.debates:
        with st.expander(f"{debate.symbol} transcript"):
            for turn in debate.transcript:
                st.markdown(f"**Round {turn.round}, {turn.speaker}, {turn.move}**")
                st.markdown(plain(turn.text))
                st.caption(f"Board after this turn: bull {turn.bull_total:g}, bear {turn.bear_total:g}")
            if debate.board:
                st.dataframe(pd.DataFrame([{
                    "Side": arg.side,
                    "Claim": arg.claim,
                    "Weight": arg.weight,
                    "Answered by": arg.rebutted_by or "",
                } for arg in debate.board]), hide_index=True, width="stretch")


def _tab_decision(out) -> None:
    plan = out.plan
    st.markdown(plain(plan.message or "The Decision Agent ranks assets by expected return minus risk, after the debate adjustment."))
    st.caption(f"Plan status {plan.status}, risk aversion {plan.risk_aversion:g}")
    st.markdown("**Proposed before the Safety Guard looked at it**")
    if plan.actions:
        st.dataframe(_actions_frame(plan.actions), hide_index=True, width="stretch")
    else:
        st.write("No actions proposed.")
    if plan.skipped:
        st.markdown("**Left out, and why**")
        st.dataframe(pd.DataFrame([{"Symbol": k, "Why": v} for k, v in plan.skipped.items()]),
                     hide_index=True, width="stretch")


def _tab_guard(out) -> None:
    st.write("The Safety Guard checks every step. If one breaks a limit, the Decision Agent shrinks or drops it "
             "and the guard checks again, up to five rounds. Your limits are never relaxed.")
    if not out.revisions:
        st.info("No safety rounds were recorded.")
        return
    rows = []
    for r in out.revisions:
        cls = {"APPROVED": "up", "BLOCKED": "down", "HALTED": "down"}.get(r.status, "flat")
        rule = (f'{esc(RULE_NAMES.get(r.rule, r.rule))}<span class="wg-code">{esc(r.rule)}</span>') if r.rule else "none"
        rows.append(
            f'<tr><td class="num">{r.round}</td><td class="{cls}">{esc(r.status.title())}</td><td>{rule}</td>'
            f'<td>{esc(r.blocked_action or "none")}</td><td>{esc(r.revision or "none")}</td></tr>'
        )
    head = '<tr><th class="num">Round</th><th>Result</th><th>Limit hit</th><th>Blocked step</th><th>Changed to</th></tr>'
    md(f'<table class="wg-table"><thead>{head}</thead><tbody>{"".join(rows)}</tbody></table>')


def _tab_analysis(out) -> None:
    st.write("The Analysis Agent trains a linear regression and a random forest on daily returns, keeps the better "
             "one, and reports risk beside the forecast.")
    rows = _analyses(out)
    if rows:
        st.dataframe(_analysis_frame(rows), hide_index=True, width="stretch")
        return
    if not out.debates:
        st.info("This run produced no analysis. Check the notices above.")
        return
    st.caption("This version of the pipeline does not return the raw forecast numbers, "
               "so this table shows what the analysis led to: each asset's rating and the debate scores.")
    deciding = (out.fact_sheet or {}).get("debates", {})
    st.dataframe(pd.DataFrame([{
        "Asset": d.symbol,
        "Rating": d.rating,
        "Bull score": f"{d.bull_score:g}",
        "Bear score": f"{d.bear_score:g}",
        "Deciding arguments": deciding.get(d.symbol, {}).get("deciding", ""),
    } for d in out.debates]), hide_index=True, width="stretch")


def _advice_and_chat(out) -> None:
    s = st.session_state
    rec = out.recommendation
    with st.container(key="plate_outside"):
        _ptitle("Want to go beyond your limits?")
        if rec is None:
            st.write(plain(out.recommendation_note or "No single change to your limits was worth suggesting."))
        else:
            st.markdown(plain(rec.explanation))
            c1, c2, c3 = st.columns(3)
            c1.metric("Extra yearly return", f"{rec.expected_return_delta:+.1%}")
            c2.metric("Change in ups and downs", f"{rec.volatility_delta:+.1%}")
            c3.metric("Change in worst fall", f"{rec.drawdown_delta:+.1%}")
            st.caption(rec.relaxed_constraint)
            st.button("Accept and run again", key="accept_rec", type="primary",
                      on_click=_queue_update, args=(rec.profile_update,))

    with st.container(key="plate_chat"):
        _ptitle("Ask about this plan")
        _hint("Ask why, or ask for a change like leaving out gold. A change is only made after you say yes.")
        for message in s.chat:
            with st.chat_message("user" if message["role"] == "user" else "assistant"):
                st.markdown(plain(message["text"]))

        pending = s.pending
        if pending:
            st.info(pending.get("confirm", "Run again with this change?"))
            yes, no = st.columns(2)
            yes.button("Yes, run again", key="pend_yes", on_click=_queue_update,
                       args=(pending["profile_update"],), width="stretch")
            no.button("No, keep this plan", key="pend_no", on_click=_decline_pending, width="stretch")

        question = st.chat_input("Why so much in savings? Leave out gold? Accept the recommendation?")
        if question:
            llm = decision_llm() if s.d_llm else None
            answer, intent = answer_question(question, out.fact_sheet, s.chat, llm)
            s.chat = s.chat + [{"role": "user", "text": question}, {"role": "agent", "text": answer}]
            s.pending = intent if intent["kind"] != "question" else None
            st.rerun()


def _results(out) -> None:
    status = out.guard_status
    cls = {"APPROVED": "ok", "BLOCKED": "bad", "HALTED": "bad"}.get(status, "warn")
    sub = {
        "APPROVED": "The Safety Guard accepted the plan.",
        "BLOCKED": "A limit could not be satisfied.",
        "HALTED": "The stop-loss stopped all trading.",
    }.get(status, "")
    used_llm = out.explanation.strip() != template_explanation(out.fact_sheet).strip()

    md(f'<div class="wg-tag {cls}">{esc(status.title())}<small>{esc(sub)}</small></div>')
    st.markdown(
        f'<div class="wg-facts">{_count(len(out.approved_actions), "step")} approved, '
        f'{esc(money(out.plan.cash_left))} kept as cash, '
        f'{_count(len(out.revisions), "safety check round")}.</div>'.replace("$", "&#36;"),
        unsafe_allow_html=True,
    )

    if len(out.warnings) == 1:
        st.warning(out.warnings[0])
    elif out.warnings:
        with st.expander(f"{_count(len(out.warnings), 'notice')} from the agents"):
            for note in out.warnings:
                st.warning(note)

    with st.container(key="plate_memo"):
        _ptitle("The plan in words")
        st.caption("Written by the language model." if used_llm
                   else "Written from a template. The language model was off, unavailable, or its reply was rejected.")
        st.markdown(plain(out.explanation.replace("\n", "\n\n")))
        st.caption(DISCLAIMER)

    left, right = st.columns([1.3, 1])
    with left:
        with st.container(key="plate_actions"):
            _ptitle("What to do")
            if out.approved_actions:
                st.dataframe(_steps_frame(out.approved_actions), hide_index=True, width="stretch")
            else:
                st.info("No trades were approved.")
    with right:
        with st.container(key="plate_alloc"):
            _ptitle("Where the money ends up")
            targets = out.plan.target_values
            if targets:
                st.bar_chart(pd.DataFrame({"USD": pd.Series(targets)}), horizontal=True, color="#2c6e9b")
            else:
                st.caption("No target split for this run.")

    with st.expander("How the agents got here"):
        t1, t2, t3, t4 = st.tabs(["Debates", "Decision", "Safety rounds", "Analysis"])
        with t1:
            _tab_debate(out)
        with t2:
            _tab_decision(out)
        with t3:
            _tab_guard(out)
        with t4:
            _tab_analysis(out)

    _advice_and_chat(out)


def _page_desk() -> None:
    s = st.session_state
    _page_head(
        "Run the agents",
        "Tell the agents what you want. They study the market, debate, draft a plan, and a safety check "
        "keeps it inside your limits. Nothing is bought or sold.",
    )
    problems = _problems()

    left, right = st.columns([1.25, 1])
    with left:
        with st.container(key="plate_ask"):
            _ptitle("What do you want?")
            st.text_area("Your instruction", key="d_goal", height=110, label_visibility="collapsed",
                         placeholder="For example: I want growth but can't lose more than 10%")
            ex = st.columns(len(EXAMPLES))
            for col, (label, text) in zip(ex, EXAMPLES):
                col.button(label, key=f"ex_{label}", on_click=_set_goal, args=(text,), width="stretch")
            b1, b2 = st.columns(2)
            b1.button("Fill in my limits from this sentence", key="preview", on_click=_on_preview, width="stretch",
                      help="Turns the sentence into limits on My portfolio without running anything.")
            b2.button("Get my plan", key="run", type="primary", on_click=_on_run, width="stretch",
                      disabled=bool(problems))
            _hint("If you change the sentence, Get my plan reads it first and updates your limits.")
            with st.expander("Options"):
                st.toggle("Use the language model", key="d_llm",
                          help="Reads your sentence, words the debate and the plan, and answers questions. Needs a key in .env. Without one the agents use plain rules and template text.")
                st.toggle("Use cached prices only", key="d_offline",
                          help="Skips the price download and uses the history already saved in the database.")
    with right:
        with st.container(key="plate_inforce"):
            _ptitle("Your limits for this run")
            md(_limits_html())
            for problem in problems:
                st.warning(problem)
            st.caption("Change these on the My portfolio page.")

    notice = s.notice
    if notice:
        kind, text = notice
        {"ok": st.success, "warn": st.warning, "error": st.error}.get(kind, st.info)(text)
        s.notice = None

    if s.queued:
        s.queued = False
        if not problems:
            _execute()

    if s.run_error:
        st.error(f"The run failed. {s.run_error}")

    md(_chain_html(s.out))
    if s.out is None:
        st.info("No plan yet. Press Get my plan to see it.")
        return
    _results(s.out)


# ------------------------------------------------------------------ tests

def _summarize_tests(log: str) -> str | None:
    if not llm_client.available():
        return None
    system = (
        "You explain pytest output to a student in plain English. Start with one sentence saying "
        "whether everything passed. If something failed, name the failing tests and say in simple "
        "words what each was checking. Use only what the log shows and invent nothing. "
        "At most 80 words, no bullet lists."
    )
    try:
        return llm_client.chat_with_fallback("decision", system, "Explain this pytest run:\n\n" + log[-7000:])
    except llm_client.LLMUnavailable:
        return None


def _run_tests(choice: str) -> None:
    s = st.session_state
    try:
        import pytest  # noqa: F401
    except ImportError:
        s.bench = {"suite": choice, "code": 1, "summary": None,
                   "log": "pytest is not installed for this Python.\nInstall it with: python -m pip install pytest"}
        return
    target = ROOT / TEST_SUITES[choice]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    try:
        with st.spinner(f"Running pytest on {TEST_SUITES[choice]}"):
            done = subprocess.run(
                [sys.executable, "-m", "pytest", str(target), "-q", "--tb=line"],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
            )
        log = (done.stdout or "") + (done.stderr or "")
        code = done.returncode
    except subprocess.TimeoutExpired:
        log, code = "The tests ran for more than 5 minutes and were stopped.", 1
    summary = _summarize_tests(log) if s.bench_explain else None
    s.bench = {"suite": choice, "code": code, "summary": summary, "log": log}


def _page_tests() -> None:
    s = st.session_state
    _page_head(
        "Tests",
        "Run the project's automated tests from here. They need no network. With a language-model key set, "
        "the result can also be explained in plain words.",
    )
    with st.container(key="plate_bench"):
        _ptitle("Choose what to test")
        c1, c2 = st.columns([2, 1])
        c1.selectbox("Suite", list(TEST_SUITES), key="bench_suite", label_visibility="collapsed")
        run = c2.button("Run tests", key="bench_run", type="primary", width="stretch")
        st.caption(TEST_NOTES.get(s.bench_suite, ""))
        st.toggle("Explain the result with the language model", key="bench_explain")

    if run:
        _run_tests(s.bench_suite)

    bench = s.bench
    if bench is None:
        st.info("No tests have been run in this session.")
        return

    passed = bench["code"] == 0
    lines = [line for line in bench["log"].strip().splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    md(f'<div class="wg-tag {"ok" if passed else "bad"}">{"Passed" if passed else "Failed"}'
       f'<small>{esc(bench["suite"])}: {esc(last)}</small></div>')
    if bench["summary"]:
        _ptitle("What the run means")
        st.markdown(plain(bench["summary"]))
    elif s.bench_explain and not llm_client.available():
        st.caption("No GROQ_API_KEY or GEMINI_API_KEY is set, so the log is shown as pytest wrote it.")
    st.code(bench["log"] or "(no output)", language="text")


# ------------------------------------------------------------------ app

def main() -> None:
    st.set_page_config(page_title="WealthGuard", page_icon=":material/shield:", layout="wide")
    load_env()
    md(f"<style>{CSS}</style>")
    _init_state()
    _masthead()
    _tripwire()

    desk, portfolio, market, tests = st.tabs(["Run the agents", "My portfolio", "Market data", "Tests"])
    with desk:
        _page_desk()
    with portfolio:
        _page_portfolio()
    with market:
        _page_market()
    with tests:
        _page_tests()

    md(f'<div class="wg-foottxt">{esc(DISCLAIMER)}</div>')


main()
