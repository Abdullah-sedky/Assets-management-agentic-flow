"""Goal-first Streamlit interface for the WealthGuard practice simulator."""

from __future__ import annotations

import html
import re
import sqlite3
import sys
import threading
from pathlib import Path
from uuid import uuid4

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from wealth_investor.agents.decision_agent import PortfolioState
from wealth_investor.agents.decision_agent.goal_parser import extract_goal
from wealth_investor.agents.decision_agent.explanations import money
from wealth_investor.agents.safety_guard import Monitor as monitor
from wealth_investor.agents.safety_guard.safety_guard import stop_loss_triggered
from wealth_investor.agents.decision_agent_ext.llm import (
    answer_question, decision_llm, template_explanation,
)
from wealth_investor.common import llm_client
from wealth_investor.orchestrator import apply_update, build_workflow, run_pipeline
from wealth_investor.pipeline.workflow_graph import workflow_dot
from wealth_investor.data_agents import sync as data_sync
from wealth_investor.portfolio import paper
from wealth_investor import users

STYLE = """
<style>
:root{
  --paper:#f8f9f4;--card:#fff;--ink:#192821;--muted:#53665b;--rule:#dce5db;
  --green:#176044;--mint:#d8f3e4;--amber:#805200;--red:#a12c3d;
}
.stApp{background:var(--paper);color:var(--ink);font-variant-numeric:tabular-nums}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"],#MainMenu,footer{visibility:hidden}
.block-container{max-width:790px;padding-top:2rem;padding-bottom:4rem}
.wg-brand{display:flex;align-items:center;gap:.55rem;font-weight:750;font-size:1.1rem;letter-spacing:-.035em}
.wg-brand i{display:grid;place-items:center;width:29px;height:29px;border-radius:50%;background:#173c2f;color:#fff;font-size:.8rem;font-style:normal}
.wg-mode{font-size:.75rem;font-weight:650;color:#265440;background:#e7efe6;border-radius:999px;padding:.25rem .6rem;margin-left:.3rem}
.wg-hero{padding:clamp(2.2rem,8vw,4.6rem) 0 1.5rem;text-align:center}
.wg-hero h1{padding:0;margin:0 auto;font-size:clamp(2.05rem,6.5vw,4.2rem);line-height:1.04;letter-spacing:-.075em;color:var(--ink);font-weight:750}
.wg-hero h1 em{font:italic 500 1.06em/1.03 Georgia,serif;color:var(--green);letter-spacing:-.065em}
.wg-hero p{max-width:46ch;margin:1rem auto 0;color:var(--muted);font-size:1rem;line-height:1.55}
.wg-heading{margin:1.25rem 0 .15rem;font-size:clamp(1.6rem,4vw,2.3rem);font-weight:750;letter-spacing:-.055em}
.wg-summary{margin:0;padding:0;list-style:none;border-top:1px solid var(--rule)}
.wg-row{display:flex;align-items:center;gap:.8rem;padding:.75rem .05rem;border-bottom:1px solid var(--rule)}
.wg-dot{display:grid;place-items:center;flex:none;width:25px;height:25px;border-radius:50%;background:#e9eee8;color:#53665b;font-weight:750;font-size:.84rem}
.wg-row.good .wg-dot{background:var(--mint);color:var(--green)}
.wg-row.bad .wg-dot{background:#fde9ed;color:var(--red)}
.wg-row.warn .wg-dot{background:#fff0d4;color:var(--amber)}
.wg-row.current .wg-dot{background:#176044;color:white}
.wg-row strong{font-size:.94rem}
.wg-status{margin-left:auto;text-align:right;color:var(--muted);font-size:.78rem;font-weight:650}
.wg-row.good .wg-status{color:var(--green)}
.wg-row.bad .wg-status{color:var(--red)}
.wg-row.warn .wg-status{color:var(--amber)}
.wg-balance{background:#e8f3e9;border:1px solid #d4e6d7;border-radius:18px;padding:1.15rem 1.25rem;margin:.25rem 0 .7rem}
.wg-balance span{display:block;color:var(--muted);font-size:.78rem;font-weight:650}
.wg-balance strong{font-size:clamp(1.55rem,5vw,2.5rem);letter-spacing:-.055em}
.wg-balance b{display:block;font-size:.95rem;margin-top:.15rem}
.wg-gain{color:var(--green)}.wg-loss{color:var(--red)}
[data-testid="stForm"]{background:var(--card);border:1px solid var(--rule);border-radius:18px;padding:1.05rem 1.25rem;box-shadow:0 12px 30px #243c2609}
[data-baseweb="textarea"],[data-baseweb="input"]{border-color:#cbd8cd;border-radius:10px}
[data-baseweb="textarea"] textarea{font-size:1rem;line-height:1.55}
[data-testid^="stBaseButton"]{border-radius:10px;min-height:42px;font-weight:650}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-primaryFormSubmit"]{background:var(--green);border-color:var(--green);color:white}
[data-testid="stBaseButton-primary"]:hover,[data-testid="stBaseButton-primaryFormSubmit"]:hover{background:#104630;border-color:#104630;color:white}
[data-testid="stExpander"] details{border:1px solid var(--rule);background:var(--card);border-radius:13px}
.st-key-decision_chat{background:var(--card);border:1px solid var(--rule);border-radius:24px;padding:clamp(.9rem,3vw,1.6rem);box-shadow:0 14px 36px #183b2810}
.wg-chat-heading{margin:0;padding:0;color:var(--ink);font-size:clamp(1.3rem,4vw,1.7rem);font-weight:750;letter-spacing:-.045em}
.st-key-decision_transcript{border-top:1px solid var(--rule);padding-top:1rem}
.st-key-decision_transcript [data-testid="stChatMessage"]{width:fit-content;max-width:94%;padding:.8rem 1rem;background:#f2f6f2;color:var(--ink);border:1px solid #e4ece4;border-radius:6px 18px 18px 18px}
.st-key-decision_transcript [data-testid="stChatMessage"]:has(.wg-chat-user){margin-left:auto;flex-direction:row-reverse;background:#e2f3e9;border-color:#d2eadc;border-radius:18px 6px 18px 18px}
.wg-chat-sender{display:block;margin-bottom:.3rem;color:var(--green);font-size:.75rem;font-weight:750}
.wg-chat-copy{margin:0;white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.55}
.st-key-decision_suggestions [data-testid="stBaseButton-secondary"]{min-height:36px;border-radius:999px;border-color:#d2e3d7;background:#f6faf6;color:var(--green);font-size:.82rem;text-align:left}
.st-key-decision_suggestions [data-testid="stBaseButton-secondary"]:hover{border-color:var(--green);background:var(--mint)}
.st-key-decision_chat [data-testid="stChatInput"]{border-radius:16px}
@media(max-width:540px){
  .block-container{padding-top:1rem}
  .wg-hero{padding-top:2.3rem}
  .wg-row strong{font-size:.86rem}
  .wg-status{font-size:.72rem}
  [data-testid="stForm"]{padding:.85rem}
  .st-key-decision_transcript [data-testid="stChatMessage"]{max-width:100%;padding:.65rem .75rem}
}
</style>
"""

STAGES = (
    ("data", "Market data"),
    ("analysis", "Investment analysis"),
    ("risk", "Risk calculation"),
    ("debate", "Debate and ratings"),
    ("decision", "Investment decision"),
    ("guard", "Safety check"),
    ("monitor", "Portfolio monitoring"),
)
STATUSES = {
    "completed": ("good", "Done", "&#10003;"),
    "approved": ("good", "Approved", "&#10003;"),
    "monitoring": ("good", "Monitoring", "&#10003;"),
    "unavailable": ("warn", "Unavailable", "!"),
    "no_action": ("warn", "No action needed", "&#8212;"),
    "skipped": ("warn", "Skipped", "&#8212;"),
    "blocked": ("bad", "Blocked", "!"),
    "halted": ("bad", "Halted", "!"),
    "failed": ("bad", "Failed", "!"),
    "running": ("current", "In progress", "&#8230;"),
    "waiting": ("", "Waiting", "&#183;"),
}
ASSET_LABELS = {"stocks": "Stocks & equity funds", "property_funds": "Property funds",
                "commodities": "Commodities", "savings": "Bank savings"}
INVESTMENT_LABELS = {
    "AAPL": "Apple stock",
    "SPY": "S&P 500 index fund",
    "QQQ": "Nasdaq-100 index fund",
    "VNQ": "Vanguard real estate fund",
    "GLD": "Gold fund",
    "SAVINGS": "Bank savings",
}
INVESTMENT_TICKER = re.compile(r"\b(?:" + "|".join(map(re.escape, INVESTMENT_LABELS)) + r")\b")
DATA_ERRORS = (ValueError, sqlite3.Error)


def investment_label(symbol: str | None) -> str:
    return INVESTMENT_LABELS.get(symbol, symbol) if symbol else ""


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def markup(value: str) -> None:
    st.markdown(value, unsafe_allow_html=True)


def heading(text: str) -> None:
    markup(f'<h2 class="wg-heading">{esc(text)}</h2>')


def signed(value: float) -> str:
    return f"{'+' if value >= 0 else '-'}{money(abs(value))}"


def checklist(events: dict[str, str], *, running: bool = False) -> str:
    active = next((stage for stage, _ in STAGES if stage != "monitor" and stage not in events), None)
    rows = []
    for stage, label in STAGES:
        state = events.get(stage, "running" if running and stage == active else "waiting")
        color, status, mark = STATUSES[state]
        rows.append(
            f'<li class="wg-row {color}"><span class="wg-dot" aria-hidden="true">{mark}</span>'
            f'<strong>{esc(label)}</strong><span class="wg-status">{esc(status)}</span></li>'
        )
    return '<ul class="wg-summary" aria-label="Agent checklist" aria-live="polite">' + "".join(rows) + '</ul>'


@st.cache_resource(show_spinner=False)
def start_gap_sync() -> threading.Thread:
    """Once per app start: fetch the market data missed while the PC was off."""
    def run() -> None:
        try:
            data_sync.run_sync(log=lambda line: None)
        except Exception as error:  # never break the app over a data download
            print(f"gap sync failed: {error}")
    worker = threading.Thread(target=run, name="gap-sync", daemon=True)
    worker.start()
    return worker


DATASET_LABELS = {"news": "News", "bars_1m": "1-minute prices", "daily": "Daily closes",
                  "savings_rates": "Savings rates", "cbe_fx": "CBE exchange rates"}


def market_data_section() -> None:
    markup('<h3 class="wg-heading">Market data</h3>')
    try:
        status = data_sync.sync_status()
    except DATA_ERRORS as error:
        st.caption(f"Data status could not be read. {error}")
        return
    running = start_gap_sync().is_alive()
    if status.empty:
        st.info("Filling in market data for the first time..." if running
                else "No market data synced yet.")
    else:
        rows = []
        for dataset, group in status.groupby("dataset", sort=False):
            oldest = pd.to_datetime(group["synced_until"], utc=True, format="ISO8601").min()
            problems = group[~group["last_status"].str.startswith(("ok", "skipped"))]
            skipped = group[group["last_status"].str.startswith("skipped")]
            note = ("Not collected: " + skipped["last_status"].iloc[0].split(": ", 1)[-1]
                    if len(skipped) == len(group) else
                    f"Retrying {', '.join(problems['symbol'])}" if len(problems) else "Up to date")
            rows.append({"Data": DATASET_LABELS.get(dataset, dataset),
                         "Complete up to (UTC)": oldest.strftime("%Y-%m-%d %H:%M"),
                         "Added last run": int(group["rows_added"].sum()), "Status": note})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if "news" not in set(status["dataset"]):
            st.caption("News is not synced yet: it needs FINNHUB_API_KEY in .env and the Data "
                       "Agent requirements installed (finnhub-python, vaderSentiment).")
        st.caption("Data missed while the computer was off is fetched automatically when the app "
                   "or the data agents start." + (" Catching up now..." if running else ""))
    if st.button("Update market data now", disabled=running, key="sync_now"):
        with st.spinner("Fetching missed news and prices..."):
            try:
                results = data_sync.run_sync(log=lambda line: None)
            except Exception as error:
                st.error(f"Update failed. {error}")
                return
        st.success(f"Added {sum(r.rows_added for r in results)} new rows.")


def user_id() -> int:
    return st.session_state.user.user_id


def sign_in_page() -> None:
    s = st.session_state
    markup('<section class="wg-hero"><h1>Your practice plans,<br><em>kept for you.</em></h1>'
           '<p>Sign in to see your goals, your practice portfolio and the plans you ran before. '
           'Each account sees only its own data.</p></section>')
    sign_in, create = st.tabs(["Sign in", "Create account"])
    with sign_in, st.form("sign_in_form"):
        name = st.text_input("Username", key="sign_in_name")
        password = st.text_input("Password", type="password", key="sign_in_password")
        if st.form_submit_button("Sign in", type="primary", width="stretch"):
            try:
                user = users.authenticate(name, password)
            except DATA_ERRORS as error:
                st.error(f"Accounts could not be opened. {error}")
                return
            if user is None:
                st.error("Wrong username or password.")
            else:
                s.user = user
                s.page = "profile"
                st.rerun()
    with create, st.form("create_account_form"):
        name = st.text_input("Username", key="new_name",
                             help="3 to 32 letters, digits, dots, dashes or underscores.")
        password = st.text_input("Password", type="password", key="new_password",
                                 help=f"At least {users.accounts.MIN_PASSWORD_LENGTH} characters.")
        repeat = st.text_input("Repeat password", type="password", key="new_password_repeat")
        if st.form_submit_button("Create account", type="primary", width="stretch"):
            if password != repeat:
                st.error("The two passwords do not match.")
                return
            try:
                s.user = users.create_user(name, password)
                s.page = "profile"
            except ValueError as error:
                st.error(str(error))
                return
            except sqlite3.Error as error:
                st.error(f"Accounts could not be opened. {error}")
                return
            st.rerun()


def sign_out() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


@st.cache_resource
def start_stop_loss_monitor() -> threading.Event:
    """Start the live stop-loss monitor once per server, in a background thread."""
    stop = threading.Event()
    threading.Thread(target=monitor.run_forever, kwargs={"interval": 30.0, "stop": stop},
                     name="stop-loss-monitor", daemon=True).start()
    return stop


def portfolio_snapshot(account: paper.Account) -> tuple[dict, PortfolioState, pd.DataFrame, float]:
    """Quotes, portfolio, value history and peak, with the monitor's halt applied.

    While the monitor holds a guard state for this user, its peak is used (it is
    reset when the user resumes trading); otherwise the highest saved value.
    """
    quotes = paper.saved_quotes()
    history, peak = paper.observe(user_id(), account, quotes)
    guard = monitor.guard_state(user_id())
    if guard is not None:
        peak = guard.peak_value
    halted = bool(guard and guard.halted)
    return quotes, account.portfolio(quotes, halted=halted), history, peak


def goal_page() -> None:
    s = st.session_state
    if "saved_goal" not in s:
        try:
            last = users.latest_goal(user_id())
        except DATA_ERRORS:
            last = None
        s.saved_goal = last[0] if last else ""
    markup('<section class="wg-hero"><h1>Start with a goal.<br><em>Know your limits.</em></h1>'
           '<p>Tell us what you want your money to do. WealthGuard will turn your goal into a practice investment plan.</p></section>')
    with st.form("goal_form"):
        goal = st.text_area("What is your investing goal?", value=s.get("saved_goal", ""),
                            placeholder="I have $50,000 to invest at moderate risk. Keep each trade under "
                            "$10,000, put no more than 25% in any one investment, and stop trading if my "
                            "portfolio falls 10%. Use stocks and savings only.",
                            height=120)
        submitted = st.form_submit_button("Review my goal", type="primary", width="stretch")
    if submitted:
        if not goal.strip():
            st.error("Enter a goal to continue.")
            return
        try:
            profile, _ = extract_goal(goal.strip())
        except ValueError as error:
            message = str(error)
            st.error(message if message.startswith("Include these details") else
                     "An amount or percentage in your goal is out of range. Check the numbers and try again.")
            return
        if not profile.allowed_categories:
            st.error("Your goal excludes all supported investments. Update it to allow at least one.")
            return
        if profile.balance < 1:
            st.error("Mention a practice budget of at least $1.")
            return
        s.saved_goal = goal.strip()
        s.profile = profile
        try:
            users.save_goal(user_id(), s.saved_goal, profile)
        except DATA_ERRORS as error:
            st.warning(f"Your goal could not be saved to your account. {error}")
        s.page = "review"
        st.rerun()


def settings_list(profile, note: str = "From your goal") -> str:
    settings = (
        ("Investment budget", money(profile.balance)),
        ("Risk level", profile.risk_level.value.title()),
        ("Largest trade", money(profile.max_per_transaction)),
        ("Most in one investment", f"{profile.max_asset_share:.2%}"),
        ("Stop-loss threshold", f"{profile.stop_loss:.2%}"),
        ("Allowed investments", ", ".join(ASSET_LABELS[c] for c in profile.allowed_categories)),
    )
    rows = []
    for label, value in settings:
        suffix = f" &middot; {esc(note)}" if note else ""
        rows.append(f'<li class="wg-row"><strong>{esc(label)}</strong>'
                    f'<span class="wg-status">{esc(value)}{suffix}</span></li>')
    return '<ul class="wg-summary">' + "".join(rows) + '</ul>'


def review_page() -> None:
    s = st.session_state
    profile = s.profile
    heading("What we understood")
    st.text(profile.goal)
    markup(settings_list(profile))
    has_key = llm_client.available()
    s.use_llm = st.toggle("Explain with the language model", value=bool(s.get("use_llm", has_key)) and has_key,
              key="use_llm_switch", disabled=not has_key,
              help="The Decision Agent can use a language model to answer questions about your "
                   "plan, saved goals, practice portfolio, and recent plan history.")
    if not has_key:
        st.caption("No language-model key found. Add GROQ_API_KEY or GEMINI_API_KEY to the .env "
                   "file and restart the app to turn this on. Without it, the agent uses template text.")
    submitted = st.button("Run my plan", type="primary", width="stretch")
    if st.button("Back to my goal", type="tertiary"):
        s.page = "goal"
        st.rerun()
    if submitted:
        s.page = "run"
        st.rerun()


def run_page(account: paper.Account | None) -> None:
    s = st.session_state
    heading("Building your plan")
    progress = st.empty()
    events: dict[str, str] = {}
    progress.markdown(checklist(events, running=True), unsafe_allow_html=True)

    def update(stage: str, status: str) -> None:
        events[stage] = status
        progress.markdown(checklist(events, running=True), unsafe_allow_html=True)

    profile = s.profile
    try:
        s.separate_budget = False
        if account is None:
            portfolio, peak = PortfolioState(cash=profile.balance), profile.balance
        else:
            _, portfolio, _, peak = portfolio_snapshot(account)
            current_balance = portfolio.total_value()
            if round(profile.balance, 2) != round(current_balance, 2):
                s.separate_budget = True
                portfolio, peak = PortfolioState(cash=profile.balance), profile.balance
        output = run_pipeline(profile, portfolio=portfolio, peak_value=peak,
                              use_llm=bool(s.get("use_llm")) and llm_client.available(),
                              on_progress=update)
        s.chat, s.pending_change = [], None
    except Exception as error:
        first_pending = next((stage for stage, _ in STAGES if stage != "monitor" and stage not in events), None)
        if first_pending is not None:
            events[first_pending] = "failed"
        s.run_error = f"{type(error).__name__}: {error}"
        s.output = None
    else:
        s.profile = profile
        s.output = output
        s.run_error = None
        s.batch = uuid4().hex
        s.revision = account.revision if account is not None else 0
        try:
            users.record_plan(user_id(), s.batch, s.get("saved_goal", ""), profile, output)
        except DATA_ERRORS:
            pass  # the plan is still shown; only its history entry is missing
    s.events = events
    s.page = "result"
    st.rerun()


def apply_plan(account: paper.Account | None) -> None:
    s = st.session_state
    out = s.output
    try:
        if account is None:
            # An approved cash-only plan becomes a portfolio only when the user applies it.
            paper.start(user_id(), s.profile.balance)
        guard = monitor.guard_state(user_id())
        paper.apply_plan(user_id(), s.batch, s.revision, out.plan, out.approved_actions,
                         s.profile, paper.saved_quotes(),
                         halted=bool(guard and guard.halted),
                         peak=guard.peak_value if guard else None)
        users.mark_applied(user_id(), s.batch)
    except DATA_ERRORS as error:
        st.error(f"Practice trades could not be recorded. {error}")
        return
    s.events["monitor"] = "monitoring"
    s.last_profile = s.profile
    s.page = "monitor"
    st.rerun()


def explanation_source(out) -> str:
    if out.explanation.strip() == template_explanation(out.fact_sheet).strip():
        if st.session_state.get("use_llm") and llm_client.available():
            return "Template text: the language model did not answer, or used a number the agents did not compute."
        return "Template text. Turn on the language model on the review page for a written explanation."
    return "Written by the language model from the agents' numbers."


def decision_details(out) -> None:
    """The numbers behind the explanation, folded away under the conversation."""
    facts = out.fact_sheet
    with st.expander("The numbers behind this decision"):
        if facts.get("actions"):
            st.markdown("**Each decision and its reason**")
            st.dataframe(pd.DataFrame([{
                "Action": a["action"].replace("_", " ").title(),
                "Investment": investment_label(a["symbol"]),
                "Amount": a["amount"], "Reason": a["reason"],
            } for a in facts["actions"]]), hide_index=True, width="stretch")
        if facts.get("skipped"):
            st.markdown("**Not bought, and why**")
            st.dataframe(pd.DataFrame([
                {"Investment": investment_label(symbol), "Reason": reason}
                for symbol, reason in facts["skipped"].items()
            ]),
                         hide_index=True, width="stretch")
        if facts.get("debates"):
            st.markdown("**Bull vs Bear debate behind each rating**")
            st.dataframe(pd.DataFrame([{
                "Investment": investment_label(symbol), "Rating": d["rating"], "Bull score": d["bull_score"],
                "Bear score": d["bear_score"], "Deciding points": d["deciding"],
            } for symbol, d in facts["debates"].items()]), hide_index=True, width="stretch")
        if facts.get("revisions"):
            st.markdown("**Safety Guard rounds**")
            st.dataframe(pd.DataFrame([{
                "Round": r["round"], "Result": r["status"].title(),
                "Rule": r.get("rule") or "", "Blocked step": r.get("blocked_action") or "",
                "What the Decision Agent changed": r.get("revision") or "",
            } for r in facts["revisions"]]), hide_index=True, width="stretch")
        for warning in out.warnings:
            st.caption(warning)


def follow_ups(facts: dict) -> list[str]:
    """One-click questions that fit this plan."""
    questions = ["Explain it more simply"]
    bought = [a["symbol"] for a in facts.get("actions", []) if a["symbol"] != "SAVINGS"]
    if bought:
        questions.append(f"Why did you pick {investment_label(bought[0])}?")
    elif facts.get("actions"):
        questions.append("Why put the money in savings?")
    skipped = list(facts.get("skipped", {}))
    if skipped:
        questions.append(f"Why did you skip {investment_label(skipped[0])}?")
    questions.append("What did the Safety Guard check?")
    return questions


def saved_chat_context() -> dict:
    """Read the signed-in investor's saved context without changing the account."""
    if st.session_state.get("user") is None:
        return {}
    owner = user_id()
    context = {}
    saved_goal = users.latest_goal(owner)
    if saved_goal:
        goal, profile = saved_goal
        context["goal"] = goal
        context["profile"] = profile.model_dump(mode="json")
    summary = users.account_summary(owner)
    context["plan_counts"] = {key: summary[key] for key in ("plans", "applied")}
    context["recent_plans"] = users.plan_history(owner, limit=5).to_dict("records")
    account = paper.read_account(owner)
    if account:
        portfolio = account.portfolio(paper.saved_quotes())
        context["portfolio"] = {
            "starting_cash": money(account.initial_cash),
            "cash": money(portfolio.cash),
            "savings": money(portfolio.savings),
            "total": money(portfolio.total_value()),
            "investments": ", ".join(
                f"{investment_label(symbol)} ({money(value)})"
                for symbol, value in portfolio.holdings.items()
            ) or "none",
        }
    return context


def ask_agent(out, question: str) -> None:
    s = st.session_state
    llm = decision_llm() if s.get("use_llm") and llm_client.available() else None
    with st.spinner("The Decision Agent is thinking..."):
        facts = out.fact_sheet
        try:
            facts = {**facts, "saved_account": saved_chat_context()}
        except DATA_ERRORS:
            pass
        answer, intent = answer_question(question, facts, s.chat, llm)
    answer = answer.removesuffix(" (yes/no)")
    s.chat += [{"role": "user", "text": question}, {"role": "agent", "text": answer}]
    s.pending_change = intent if intent["kind"] != "question" else None


def decision_message(text: str, role: str = "agent") -> None:
    is_user = role == "user"
    with st.chat_message(
        "user" if is_user else "assistant",
        avatar=":material/person:" if is_user else ":material/auto_awesome:",
    ):
        sender = "You" if is_user else "Decision Agent"
        user_class = " wg-chat-user" if is_user else ""
        markup(
            f'<span class="wg-chat-sender{user_class}">{sender}</span>'
            f'<p class="wg-chat-copy">{esc(text)}</p>'
        )


def conversation_section(out) -> None:
    """The Decision Agent presents its decision as a conversation the user can continue."""
    s = st.session_state
    s.setdefault("chat", [])
    s.setdefault("pending_change", None)
    with st.container(key="decision_chat"):
        markup('<h3 class="wg-chat-heading">Talk to the Decision Agent</h3>')
        st.caption(explanation_source(out))

        with st.container(key="decision_transcript"):
            decision_message(INVESTMENT_TICKER.sub(
                lambda match: investment_label(match[0]), out.explanation,
            ))
            for message in s.chat:
                decision_message(message["text"], message["role"])

        change = s.pending_change
        if change:
            with st.container(horizontal=True):
                if st.button("Yes, run the plan again", type="primary", key="confirm_change"):
                    s.profile = apply_update(s.profile, change["profile_update"])
                    s.pending_change = None
                    s.page = "run"
                    st.rerun()
                if st.button("No, keep this plan", key="cancel_change"):
                    s.pending_change = None
                    s.chat.append({"role": "agent", "text": "OK, I kept the plan as it is."})
                    st.rerun()
        else:
            asked = {message["text"] for message in s.chat if message["role"] == "user"}
            options = [question for question in follow_ups(out.fact_sheet) if question not in asked]
            if options:
                st.caption("Suggested questions")
                with st.container(key="decision_suggestions", horizontal=True):
                    for question in options:
                        if st.button(question, key=f"decision_follow_up_{question}"):
                            ask_agent(out, question)
                            st.rerun()

        question = st.chat_input("Ask about this plan or request a change")
        if question:
            ask_agent(out, question)
            st.rerun()
    decision_details(out)


def result_page(account: paper.Account | None) -> None:
    s = st.session_state
    out = s.output
    safety = s.events.get("guard")
    heading("Plan ready" if safety == "approved" and out and out.approved_actions else "Plan outcome")
    markup(checklist(s.events))
    if out is None:
        st.error(s.run_error or "The agents did not return a plan.")
    else:
        if safety != "approved":
            st.warning(f"Safety check: {safety.title()}. No practice trades can be applied.")
        elif out.approved_actions:
            st.dataframe(pd.DataFrame([{
                "Action": action.action.value.replace("_", " ").title(),
                "Investment": investment_label(action.symbol),
                "Amount (USD)": money(action.amount),
            } for action in out.approved_actions]), hide_index=True, width="stretch")
            if s.get("separate_budget") and account is not None and round(account.cash, 2) < s.profile.balance:
                st.info(f"This plan needs {money(s.profile.balance)} in available cash. "
                        f"Your saved portfolio has {money(account.cash)} in cash. Revise the budget to apply a plan.")
            elif st.button("Apply practice plan and track it", key="apply_plan", type="primary", width="stretch"):
                apply_plan(account)
        else:
            st.info("The plan was checked. It has no trades to apply.")
        conversation_section(out)
    with st.expander("Agent workflow"):
        st.graphviz_chart(workflow_dot(build_workflow()))
    if st.button("Revise my goal", type="tertiary"):
        s.page = "goal"
        st.rerun()


@st.fragment(run_every="30s")
def monitoring_values() -> None:
    try:
        account = paper.read_account(user_id())
        if account is None:
            st.info("Apply an approved practice plan to start tracking your portfolio.")
            return
        quotes, portfolio, history, peak = portfolio_snapshot(account)
    except DATA_ERRORS as error:
        st.error(f"Could not refresh the portfolio. {error}")
        return
    total = portfolio.total_value()
    delta = total - account.initial_cash
    tone = "wg-gain" if delta >= 0 else "wg-loss"
    markup(f'<div class="wg-balance"><span>Practice portfolio value</span>'
           f'<strong>{esc(money(total))}</strong><b class="{tone}">{esc(signed(delta))} '
           f'({delta / account.initial_cash:+.2%}) since start</b></div>')
    open_gain = sum(portfolio.holdings[symbol] - holding.basis
                    for symbol, holding in account.holdings.items())
    a, b = st.columns(2)
    a.metric("Open gain or loss", signed(open_gain))
    b.metric("Gain or loss from sales", signed(account.realized))

    profile = st.session_state.get("last_profile")
    if portfolio.trading_halted:
        guard = monitor.guard_state(user_id())
        since = f" since {short_date(guard.halted_at)}" if guard and guard.halted_at else ""
        st.error(f"Trading halted by the live stop-loss{since}. The portfolio fell "
                 f"{(peak - total) / peak:.1%} from its peak of {money(peak)}. "
                 "No practice trades can be applied until you resume.")
        if st.button("Resume trading", key="resume_trading", type="primary"):
            try:
                monitor.resume_trading(user_id())
            except (LookupError, *DATA_ERRORS) as error:
                st.error(f"Trading could not be resumed. {error}")
            else:
                st.rerun(scope="app")
    elif profile and stop_loss_triggered(portfolio, profile, peak):
        st.warning(f"Trading halted at the {profile.stop_loss:.1%} stop-loss limit. "
                   f"Current decline from peak: {(peak - total) / peak:.1%}.")

    if account.holdings:
        now = pd.Timestamp.now(tz="UTC")
        rows = []
        for symbol, holding in sorted(account.holdings.items()):
            quote = account.mark(symbol, quotes)
            rows.append({
                "Investment": investment_label(symbol), "Shares": f"{holding.shares:.6f}",
                "Latest price": money(quote.price),
                "Gain or loss": signed(portfolio.holdings[symbol] - holding.basis),
                "Price status": quote.label(now), "Price time (UTC)": quote.at.strftime("%Y-%m-%d %H:%M"),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption(f"Cash {money(portfolio.cash)} | Savings {money(portfolio.savings)}")

    if len(history) > 1:
        with st.expander("Portfolio history"):
            history["recorded_at"] = pd.to_datetime(history["recorded_at"], utc=True)
            st.line_chart(history, x="recorded_at", y="value", color="#176044", height=220)
    st.caption("Checks saved prices every 30 seconds while open. Returns exclude dividends, fees, and savings interest.")


def plan_history_section() -> None:
    try:
        history = users.plan_history(user_id())
    except DATA_ERRORS as error:
        st.caption(f"Past plans could not be loaded. {error}")
        return
    if history.empty:
        return
    with st.expander("Your past plans"):
        history["created_at"] = pd.to_datetime(history["created_at"], utc=True).dt.strftime("%Y-%m-%d %H:%M")
        st.dataframe(history.rename(columns={
            "created_at": "Run (UTC)", "goal": "Goal", "safety_check": "Safety check",
            "trades": "Trades", "applied": "Applied"}), hide_index=True, width="stretch")


def monitor_page() -> None:
    s = st.session_state
    heading("Monitoring your practice plan")
    monitoring_values()
    plan_history_section()
    if s.get("events", {}).get("monitor") == "monitoring":
        with st.expander("Completed plan checklist"):
            markup(checklist(s.events))
    if st.button("Plan again", type="tertiary"):
        s.page = "goal"
        st.rerun()


def go(page: str, goal: str | None = None) -> None:
    """Button callback: switch page; a goal string (even empty) refills the goal box."""
    st.session_state.page = page
    if goal is not None:
        st.session_state.saved_goal = goal


def short_date(stamp: str | None) -> str:
    return "-" if not stamp else pd.Timestamp(stamp).strftime("%d %b %Y")


def profile_page(account: paper.Account | None) -> None:
    s = st.session_state
    try:
        summary = users.account_summary(user_id())
        last = users.latest_goal(user_id())
    except DATA_ERRORS as error:
        st.error(f"Your profile could not be loaded. {error}")
        return

    heading(f"Hi, {s.user.username}")
    st.caption(f"Member since {short_date(summary['created_at'])}")
    a, b = st.columns(2)
    a.button("Add a new goal", type="primary", width="stretch", on_click=go, args=("goal", ""))
    b.button("View my portfolio", width="stretch", on_click=go, args=("monitor",),
             disabled=account is None,
             help=None if account is not None else "Apply a practice plan first to start a portfolio.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Goals saved", summary["goals"])
    c2.metric("Plans run", summary["plans"])
    c3.metric("Plans applied", summary["applied"])

    markup('<h3 class="wg-heading">Your practice portfolio</h3>')
    if account is None:
        st.info("No practice portfolio yet. Add a goal, run the plan and apply it to start one.")
    else:
        try:
            _, portfolio, _, _ = portfolio_snapshot(account)
        except DATA_ERRORS as error:
            st.error(f"Could not value your portfolio. {error}")
        else:
            total = portfolio.total_value()
            invested = sum(portfolio.holdings.values())
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Total value", money(total), signed(total - account.initial_cash))
            p2.metric("Cash", money(portfolio.cash))
            p3.metric("Savings", money(portfolio.savings))
            p4.metric("Invested", money(invested))
            if portfolio.holdings:
                st.caption("Holding " + ", ".join(sorted(portfolio.holdings)))

    markup('<h3 class="wg-heading">Your current goal</h3>')
    if last is None:
        st.info("You have not saved a goal yet.")
    else:
        goal, saved = last
        st.text(goal)
        markup(settings_list(saved, note=""))
        st.button("Plan again with this goal", type="tertiary", on_click=go, args=("goal", goal))

    plan_history_section()
    market_data_section()


def main() -> None:
    st.set_page_config(page_title="WealthGuard", page_icon=":material/shield:", layout="centered")
    markup(STYLE)
    start_stop_loss_monitor()
    s = st.session_state
    s.setdefault("page", "profile")
    start_gap_sync()
    if s.get("user") is None:
        markup('<div class="wg-brand"><i aria-hidden="true">W</i>WealthGuard'
               '<span class="wg-mode">Simulation</span></div>')
        sign_in_page()
        return
    try:
        account = paper.read_account(user_id())
    except DATA_ERRORS as error:
        st.error(f"Saved portfolio could not be opened. {error}")
        return
    brand, link, who = st.columns([3, 1.4, 1.4], vertical_alignment="center")
    with brand:
        markup('<div class="wg-brand"><i aria-hidden="true">W</i>WealthGuard'
               '<span class="wg-mode">Simulation</span></div>')
    if s.page != "profile":
        link.button("My profile", type="tertiary", on_click=go, args=("profile",))
    who.button(f"Sign out {s.user.username}", type="tertiary", on_click=sign_out)

    if s.page == "profile":
        profile_page(account)
    elif s.page == "goal":
        goal_page()
    elif s.page == "review":
        review_page()
    elif s.page == "run":
        run_page(account)
    elif s.page == "result":
        result_page(account)
    else:
        monitor_page()


main()
