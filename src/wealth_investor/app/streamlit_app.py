"""WealthGuard UI: one screen for every agent, the final plan, and the tests.

Run from the repo root:

    streamlit run src/wealth_investor/app/streamlit_app.py

Nothing here places a trade. The pipeline is the existing orchestrator.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from wealth_investor.agents.decision_agent.explanations import money, pct  # noqa: E402
from wealth_investor.agents.decision_agent_ext.llm import (  # noqa: E402
    answer_question,
    template_explanation,
)
from wealth_investor.common import llm_client  # noqa: E402
from wealth_investor.common.config import DATABASE_PATH, STALE_AFTER_HOURS, load_env  # noqa: E402
from wealth_investor.data_agents import store  # noqa: E402
from wealth_investor.orchestrator import apply_update, run_pipeline  # noqa: E402

TEST_SUITES = {
    "All tests": "tests",
    "Data agent": "tests/unit/data_agent",
    "Fundamental and social data": "tests/unit/data_agents",
    "Analysis agent": "tests/unit/analysis_agent",
    "Decision agent": "tests/unit/decision_agent",
    "Decision extensions": "tests/unit/decision_agent_ext",
    "Safety guard": "tests/unit/safety_guard",
    "Bull / Bear debate": "tests/unit/research",
    "Pipeline": "tests/unit/pipeline",
    "Integration": "tests/integration",
}

RATING_COLOR = {
    "Buy": "#3dd68c",
    "Overweight": "#8fd9a8",
    "Hold": "#c5cedd",
    "Underweight": "#e0b15a",
    "Sell": "#f07178",
}


def _rating_html(rating: str) -> str:
    color = RATING_COLOR.get(rating, "#c5cedd")
    return (
        f"<span style='color:{color};font-weight:700;letter-spacing:.04em'>"
        f"{rating}</span>"
    )


def _run(user, profile=None) -> None:
    kwargs = st.session_state.run_kwargs
    with st.spinner("Running data, analysis, debate, decision, and the safety check…"):
        result = run_pipeline(profile if profile is not None else user, **kwargs)
    st.session_state.output = result
    st.session_state.profile = result.profile
    st.session_state.chat = []
    st.session_state.pending = None


def _actions_frame(actions) -> pd.DataFrame:
    rows = []
    for action in actions:
        rows.append({
            "Action": action.action.value,
            "Symbol": action.symbol or "—",
            "Amount": money(action.amount),
            "Reason": action.reason,
        })
    return pd.DataFrame(rows)


def _analysis_frame(analyses) -> pd.DataFrame:
    rows = []
    for item in analyses:
        rows.append({
            "Symbol": item.symbol,
            "Model": item.best_model,
            "Next day": f"{item.predicted_next_return:+.2%}",
            "Yearly": f"{item.expected_return:+.1%}",
            "Confidence": f"{item.confidence:.0%}",
            "Volatility": f"{item.annual_volatility:.1%}",
            "Max drawdown": f"{item.max_drawdown:.1%}",
            "RMSE": f"{item.rmse:.2%}",
            "News": "—" if item.news_sentiment is None else f"{item.news_sentiment:+.2f}",
            "Social": "—" if item.social_sentiment is None else f"{item.social_sentiment:+.2f}",
            "Earnings yield": "—" if item.earnings_yield is None else f"{item.earnings_yield:.2%}",
            "Dividend yield": "—" if item.dividend_yield is None else f"{item.dividend_yield:.2%}",
        })
    return pd.DataFrame(rows)


def _page_overview(out) -> None:
    profile = out.profile
    facts = out.fact_sheet
    used_llm = out.explanation.strip() != template_explanation(facts).strip()

    if out.warnings:
        for note in out.warnings:
            st.warning(note)

    left, right = st.columns([1.4, 1])
    with left:
        st.subheader("Plan")
        st.caption("Written by the language model" if used_llm else "Template text (no language model, or the model reply was rejected)")
        st.markdown(out.explanation.replace("\n", "\n\n"))
    with right:
        st.subheader("Profile")
        if profile is not None:
            st.markdown(
                f"**{profile.risk_level.value.title()}** · balance {money(profile.balance)}\n\n"
                f"Max per trade {money(profile.max_per_transaction)} · "
                f"max in one asset {pct(profile.max_asset_share)} · "
                f"stop-loss {pct(profile.stop_loss)}\n\n"
                f"Allowed: {', '.join(profile.allowed_categories)}"
            )
        st.metric("Safety Guard", out.guard_status)
        st.metric("Approved steps", len(out.approved_actions))

    st.subheader("Approved actions")
    if out.approved_actions:
        st.dataframe(_actions_frame(out.approved_actions), hide_index=True, width="stretch")
    else:
        st.info("No trades were approved.")

    targets = out.plan.target_values
    if targets:
        chart = pd.DataFrame({"USD": pd.Series(targets)})
        st.subheader("Target allocation")
        st.bar_chart(chart, horizontal=True)
        st.caption(f"Cash left after the plan: {money(out.plan.cash_left)}")


def _page_data() -> None:
    st.markdown(
        "Three feeds land in SQLite before analysis: live market data, "
        "fundamentals, and social sentiment. A missing heartbeat means that feed "
        "has not reported yet."
    )
    beats = store.latest_heartbeats(DATABASE_PATH)
    rows = []
    names = list(dict.fromkeys([*STALE_AFTER_HOURS, *beats]))
    for name in names:
        beat_at, status = beats.get(name, ("—", "missing"))
        limit = STALE_AFTER_HOURS.get(name)
        rows.append({
            "Agent": name,
            "Last status": status,
            "Last heartbeat": beat_at,
            "Stale after": "—" if limit is None else f"{limit:g} h",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    db = DATABASE_PATH
    if db.is_file():
        st.caption(f"Database: {db}")
    else:
        st.info("No market database yet. The pipeline can still use a downloaded or cached price history.")


def _page_analysis(out) -> None:
    st.markdown(
        "The Analysis Agent trains a linear regression and a random forest on daily "
        "returns, keeps the better model, and reports risk beside the forecast."
    )
    if not out.analyses:
        st.info("This run produced no analysis. Check the warnings on Overview.")
        return
    st.dataframe(_analysis_frame(out.analyses), hide_index=True, width="stretch")


def _page_debate(out) -> None:
    st.markdown(
        "Each asset gets its own Bull versus Bear negotiation. Scores are argument "
        "weights, and the Decision Agent rates the result on a five-level scale."
    )
    if not out.debates:
        st.info("No debates in this run.")
        return
    cols = st.columns(len(out.debates))
    for col, debate in zip(cols, out.debates):
        with col:
            st.markdown(f"### {debate.symbol}")
            st.markdown(_rating_html(debate.rating), unsafe_allow_html=True)
            st.caption(f"{debate.rounds_played} rounds · ended by {debate.ended_by.replace('_', ' ')}")
            a, b = st.columns(2)
            a.metric("Bull", f"{debate.bull_score:g}")
            b.metric("Bear", f"{debate.bear_score:g}")
    for debate in out.debates:
        with st.expander(f"{debate.symbol} transcript", expanded=False):
            for turn in debate.transcript:
                who = "Bull" if turn.speaker == "Bull" else "Bear"
                st.markdown(f"**Round {turn.round} · {who} · {turn.move}**")
                st.write(turn.text)
                st.caption(f"Board after this turn: Bull {turn.bull_total:g} · Bear {turn.bear_total:g}")
            if debate.board:
                board = pd.DataFrame([{
                    "Side": arg.side,
                    "Claim": arg.claim,
                    "Weight": arg.weight,
                    "Rebutted by": arg.rebutted_by or "",
                } for arg in debate.board])
                st.dataframe(board, hide_index=True, width="stretch")


def _page_decision(out) -> None:
    plan = out.plan
    st.markdown(plan.message or "The Decision Agent ranks assets by utility after the debate adjustment.")
    st.caption(f"Status {plan.status} · risk aversion λ = {plan.risk_aversion:g}")
    proposed = plan.actions
    st.subheader("Proposed before the final guard result")
    if proposed:
        st.dataframe(_actions_frame(proposed), hide_index=True, width="stretch")
    else:
        st.write("No actions proposed.")
    if plan.skipped:
        st.subheader("Skipped")
        st.dataframe(
            pd.DataFrame([{"Symbol": k, "Why": v} for k, v in plan.skipped.items()]),
            hide_index=True,
            width="stretch",
        )


def _page_guard(out) -> None:
    st.markdown(
        "The Safety Guard can block a step. The Decision Agent then shrinks or drops "
        "it and proposes again, up to five rounds. Hard rules are never relaxed."
    )
    if not out.revisions:
        st.info("No negotiation rounds were recorded.")
        return
    for revision in out.revisions:
        label = f"Round {revision.round}: {revision.status}"
        if revision.rule:
            st.error(
                f"{label} — {revision.blocked_action} broke {revision.rule}. "
                f"Revised to {revision.revision}."
            )
        elif revision.status == "APPROVED":
            st.success(label)
        elif revision.status == "HALTED":
            st.warning(label + " — stop-loss halt.")
        else:
            st.write(label)


def _page_final(out) -> None:
    _page_overview(out)
    st.divider()
    st.subheader("Outside the current constraints")
    rec = out.recommendation
    if rec is None:
        st.write(out.recommendation_note or "No single relaxed setting was worth suggesting.")
    else:
        st.markdown(rec.explanation)
        c1, c2, c3 = st.columns(3)
        c1.metric("Extra yearly return", f"{rec.expected_return_delta:+.1%}")
        c2.metric("Volatility change", f"{rec.volatility_delta:+.1%}")
        c3.metric("Drawdown change", f"{rec.drawdown_delta:+.1%}")
        st.caption(rec.relaxed_constraint)
        if st.button("Accept and re-run", type="primary"):
            updated = apply_update(st.session_state.profile, rec.profile_update)
            _run(None, profile=updated)
            st.rerun()

    st.divider()
    st.subheader("Ask about this plan")
    st.caption("Numbers in an answer have to come from this run. A request to change the profile is confirmed before anything re-runs.")
    for message in st.session_state.chat:
        with st.chat_message("user" if message["role"] == "user" else "assistant"):
            st.write(message["text"])

    pending = st.session_state.pending
    if pending:
        st.info(pending.get("confirm", "Re-run with this change?"))
        yes, no = st.columns(2)
        if yes.button("Yes, re-run"):
            updated = apply_update(st.session_state.profile, pending["profile_update"])
            st.session_state.pending = None
            _run(None, profile=updated)
            st.rerun()
        if no.button("No, keep this plan"):
            st.session_state.chat.append({"role": "agent", "text": "Kept the current plan."})
            st.session_state.pending = None
            st.rerun()

    question = st.chat_input("Why so much in savings? Exclude gold? Accept the recommendation?")
    if question:
        llm = None
        if st.session_state.run_kwargs.get("use_llm"):
            from wealth_investor.agents.decision_agent_ext.llm import decision_llm
            llm = decision_llm()
        answer, intent = answer_question(question, out.fact_sheet, st.session_state.chat, llm)
        st.session_state.chat += [
            {"role": "user", "text": question},
            {"role": "agent", "text": answer},
        ]
        st.session_state.pending = intent if intent["kind"] != "question" else None
        st.rerun()


def _summarize_tests(log: str) -> str | None:
    if not llm_client.available():
        return None
    system = (
        "You explain pytest output for a student investment project. "
        "Use only what the log shows. Name failing tests if any, and say what still passed. "
        "Under 160 words. Do not invent results."
    )
    clipped = log[-7000:]
    try:
        return llm_client.chat_with_fallback(
            "decision", system, "Summarize this pytest run:\n\n" + clipped,
        )
    except llm_client.LLMUnavailable:
        return None


def _page_tests() -> None:
    st.markdown(
        "These are the project's automated tests. They do not need a network connection. "
        "If a language-model key is set, the log is also rewritten in plain language."
    )
    choice = st.selectbox("Suite", list(TEST_SUITES))
    if st.button("Run tests", type="primary"):
        try:
            import pytest  # noqa: F401
        except ImportError:
            st.session_state.test_log = (
                "pytest is not installed for this Python.\n"
                "Install it with: python -m pip install pytest"
            )
            st.session_state.test_code = 1
            st.session_state.test_summary = None
            st.rerun()
        target = ROOT / TEST_SUITES[choice]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        with st.spinner(f"pytest {TEST_SUITES[choice]}"):
            completed = subprocess.run(
                [sys.executable, "-m", "pytest", str(target), "-q", "--tb=line"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
        log = (completed.stdout or "") + (completed.stderr or "")
        st.session_state.test_log = log
        st.session_state.test_code = completed.returncode
        st.session_state.test_summary = _summarize_tests(log) if st.session_state.get("explain_tests", True) else None

    explain = st.checkbox("Explain the log with the language model", value=True, key="explain_tests")
    if "test_log" not in st.session_state:
        return
    code = st.session_state.test_code
    if code == 0:
        st.success("Passed")
    else:
        st.error(f"pytest exited {code}")
    if explain and st.session_state.get("test_summary"):
        st.subheader("What the run means")
        st.write(st.session_state.test_summary)
    elif explain and not llm_client.available():
        st.caption("No GROQ_API_KEY or GEMINI_API_KEY, so the log is shown as pytest wrote it.")
    st.code(st.session_state.test_log or "(no output)", language="text")


def main() -> None:
    st.set_page_config(page_title="WealthGuard", page_icon="◆", layout="wide")
    load_env()
    st.markdown(
        """
        <style>
        .block-container {padding-top: 1.4rem; max-width: 1180px;}
        h1 {font-weight: 650; letter-spacing: -0.03em;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    if "output" not in st.session_state:
        st.session_state.output = None
        st.session_state.chat = []
        st.session_state.pending = None
        st.session_state.profile = None
        st.session_state.run_kwargs = {}

    with st.sidebar:
        st.markdown("### WealthGuard")
        st.caption("Advisor demo. No orders are sent.")
        mode = st.radio("Investor", ["Risk profile", "Goal in their own words"], horizontal=False)
        risk = st.selectbox("Risk profile", ["conservative", "moderate", "aggressive"], index=1)
        goal = st.text_area(
            "Goal",
            value="I want growth but can't lose more than 10%",
            height=90,
        )
        balance = st.number_input("Balance (USD)", min_value=1000.0, value=100_000.0, step=1000.0)
        use_llm = st.toggle("Language model for debate wording, explanation, and chat", value=llm_client.available())
        offline = st.toggle("Offline prices (cached history only)", value=False)
        if st.button("Run pipeline", type="primary", width="stretch"):
            st.session_state.run_kwargs = dict(
                use_llm=use_llm,
                balance=float(balance),
                offline=offline,
                log=True,
            )
            user = goal.strip() if mode.startswith("Goal") and goal.strip() else risk
            try:
                _run(user)
            except Exception as error:
                st.exception(error)
        st.caption(
            "Keys live in `.env` (`GROQ_API_KEY`, `GEMINI_API_KEY`). "
            "Without them, explanations fall back to templates."
        )

    st.title("WealthGuard")
    st.caption("Data agents → analysis → Bull/Bear debate → decision → safety guard → explanation")

    out = st.session_state.output
    tabs = st.tabs([
        "Final plan",
        "Data",
        "Analysis",
        "Bull / Bear",
        "Decision",
        "Safety Guard",
        "Tests",
    ])
    with tabs[0]:
        if out is None:
            st.markdown(
                "Set a profile or a goal in the sidebar and run the pipeline. "
                "The same result is then split across the agent tabs. "
                "The language model writes the closing explanation and can answer follow-ups. "
                "It is also used, when a key is present, to explain a test run."
            )
        else:
            _page_final(out)
    with tabs[1]:
        _page_data()
    with tabs[2]:
        if out is None:
            st.info("Run the pipeline to see forecasts and risk.")
        else:
            _page_analysis(out)
    with tabs[3]:
        if out is None:
            st.info("Run the pipeline to see each debate.")
        else:
            _page_debate(out)
    with tabs[4]:
        if out is None:
            st.info("Run the pipeline to see the proposed allocation.")
        else:
            _page_decision(out)
    with tabs[5]:
        if out is None:
            st.info("Run the pipeline to see the guard negotiation.")
        else:
            _page_guard(out)
    with tabs[6]:
        _page_tests()


main()
