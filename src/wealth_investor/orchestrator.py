"""WealthGuard AI orchestrator: the whole agreed workflow in one call.

    data snapshot (SQLite) -> Analysis Agent -> AnalysisResult adapter
      -> Bull/Bear debate per asset -> judge ratings
      -> debate-aware Decision Agent -> Safety Guard negotiation (revise loop)
      -> outside-constraint recommendation -> explanation (LLM or template)

The existing draft pipeline modules are left as they are. Nothing here places
trades; the output is the approved plan plus its explanation.

    python -m wealth_investor.orchestrator --profile moderate --no-llm
    python -m wealth_investor.orchestrator --goal "I want growth but can't lose more than 10%"
    python -m wealth_investor.orchestrator --chat
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from wealth_investor.agents.analysis_agent import run_analysis
from wealth_investor.agents.analysis_agent.result_adapter import to_results
from wealth_investor.agents.decision_agent import (
    ActionType,
    PortfolioState,
    RiskLevel,
    UserProfile,
    load_asset_types,
    load_savings_rate,
    parse_goal,
)
from wealth_investor.agents.decision_agent.explanations import money
from wealth_investor.agents.decision_agent.goal_parser import (
    DEFAULT_ASSET_SHARE,
    DEFAULT_STOP_LOSS,
    DEFAULT_TRANSACTION_SHARE,
)
from wealth_investor.agents.decision_agent_ext.debate_aware import make_debate_aware_decisions
from wealth_investor.agents.decision_agent_ext.guard_loop import check_plan, revise_blocked_plan
from wealth_investor.agents.decision_agent_ext.llm import answer_question, decision_llm, explain
from wealth_investor.agents.decision_agent_ext.recommendation import recommend
from wealth_investor.common import llm_client
from wealth_investor.common.config import (
    DATABASE_PATH, MAX_REVISION_ROUNDS, STALE_AFTER_HOURS, load_env,
)
from wealth_investor.common.schemas import DecisionOutput
from wealth_investor.data_agents import store
from wealth_investor.pipeline.workflow_graph import WorkflowState, compile_workflow
from wealth_investor.research import run_debates
from wealth_investor.research.prompts import make_wording


# ------------------------------------------------------------------ inputs

def profile_for(risk: str, balance: float) -> UserProfile:
    level = RiskLevel(risk)
    return UserProfile(
        balance=balance, risk_level=level,
        max_per_transaction=round(balance * DEFAULT_TRANSACTION_SHARE, 2),
        max_asset_share=DEFAULT_ASSET_SHARE[level],
        stop_loss=DEFAULT_STOP_LOSS[level],
    )


def load_prices(db_path: Path, offline: bool, warnings: list[str]) -> pd.DataFrame:
    """Use the Data Agent's completed daily history for forecasting."""
    from wealth_investor.agents.analysis_agent.data_sources import load_historical_data

    return load_historical_data(db_path, refresh=not offline, warnings=warnings)


def stale_agents(db_path: Path) -> list[str]:
    now = datetime.now(timezone.utc)
    notes = []
    beats = store.latest_heartbeats(db_path)
    for agent, hours in STALE_AFTER_HOURS.items():
        if agent not in beats:
            notes.append(f"No heartbeat from the {agent} data agent yet.")
            continue
        beat_at, status = beats[agent]
        age = now - datetime.fromisoformat(beat_at)
        if age.total_seconds() > hours * 3600 or status != "ok":
            notes.append(f"The {agent} data agent is stale or failing "
                         f"(last {status} at {beat_at}).")
    return notes


# ------------------------------------------------------------------ fact sheet

def build_fact_sheet(profile, portfolio, plan, negotiation, debates, ratings, rec, rec_note) -> dict:
    """Display-ready facts. The LLM may only use numbers that appear here."""

    actions = negotiation.approved_actions if negotiation.status == "APPROVED" else []
    cash_after_plan = portfolio.cash + sum(
        action.amount if action.action == ActionType.SELL else -action.amount
        for action in actions
    )
    return {
        "summary": plan.message,
        "cash_after_plan": money(cash_after_plan),
        "portfolio_before_plan": {
            "total": money(portfolio.total_value()),
            "cash": money(portfolio.cash),
            "savings": money(portfolio.savings),
            "holdings": {symbol: money(value) for symbol, value in portfolio.holdings.items()},
        },
        "profile": {
            "goal": profile.goal,
            "risk_level": profile.risk_level.value, "balance": money(profile.balance),
            "max_per_transaction": money(profile.max_per_transaction),
            "max_asset_share": f"{profile.max_asset_share:.2%}",
            "stop_loss": f"{profile.stop_loss:.2%}",
            "allowed_categories": profile.allowed_categories,
        },
        "actions": [{"action": a.action.value, "symbol": a.symbol, "amount": money(a.amount),
                     "reason": a.reason} for a in actions],
        "skipped": plan.skipped,
        "ratings": ratings,
        "debates": {d.symbol: {
            "rating": d.rating, "bull_score": d.bull_score, "bear_score": d.bear_score,
            "deciding": "; ".join(a.claim for a in sorted(d.board, key=lambda a: -a.weight)[:3]),
        } for d in debates},
        "guard_status": negotiation.status,
        "revisions": [r.model_dump() for r in negotiation.rounds],
        "recommendation": None if rec is None else {
            "relaxed_constraint": rec.relaxed_constraint,
            "explanation": rec.explanation,
            "profile_update": rec.profile_update,
        },
        "recommendation_note": rec_note,
    }


# ------------------------------------------------------------------ pipeline

def run_pipeline(
    user: str | UserProfile = "moderate",
    use_llm: bool = True,
    *,
    balance: float = 100_000,
    portfolio: PortfolioState | None = None,
    prices: pd.DataFrame | None = None,
    db_path: Path = DATABASE_PATH,
    offline: bool = False,
    asset_types: dict[str, str] | None = None,
    savings_rate: float | None = None,
    peak_value: float | None = None,
    debate_settings: dict | None = None,
    chat_fn=None,
    log: bool = True,
    on_progress: Callable[[str, str], None] | None = None,
) -> DecisionOutput:
    """Run the full workflow once and return the checked plan with its explanation."""

    def report(stage: str, status: str) -> None:
        if on_progress is not None:
            on_progress(stage, status)

    load_env()
    warnings = stale_agents(db_path) if log else []

    llm = None
    wording = None
    if use_llm:
        llm = decision_llm(chat_fn) if chat_fn else decision_llm()
        if llm is None:
            warnings.append("No LLM key set; using template text.")
        else:
            fn = chat_fn or llm_client.chat
            wording = make_wording(
                lambda s, u: llm_client.chat_with_fallback("bull", s, u, fn),
                lambda s, u: llm_client.chat_with_fallback("bear", s, u, fn),
            )

    # 1. The user: words -> UserProfile (LLM first, keyword rules as fallback)
    if isinstance(user, UserProfile):
        profile = user
    elif user in {r.value for r in RiskLevel}:
        profile = profile_for(user, balance)
    else:
        profile = parse_goal(user, balance, llm=llm)

    portfolio = portfolio or PortfolioState(cash=profile.balance)
    asset_types = asset_types or load_asset_types()
    savings_rate = load_savings_rate(profile.balance) if savings_rate is None else savings_rate
    peak = max(peak_value or 0.0, portfolio.total_value())

    state: WorkflowState = {
        "profile": profile,
        "portfolio": portfolio,
        "asset_types": asset_types,
        "savings_rate": savings_rate,
        "peak": peak,
        "prices": prices,
        "db_path": db_path,
        "offline": offline,
        "warnings": warnings,
        "llm": llm,
        "wording": wording,
        "debate_settings": debate_settings,
        "report": report,
        "log": log,
    }
    # LangGraph's step cap. Each revision is 2 steps (Decision + Safety Guard), and a
    # plan has at most one action per asset plus savings, so this never cuts the loop short.
    max_actions = len(asset_types) + 1
    with llm_client.run_budget():  # caps LLM calls, stops retrying a dead provider
        return build_workflow().invoke(
            state, config={"recursion_limit": 2 * MAX_REVISION_ROUNDS * max_actions + 10}
        )["output"]


def _load_data(state: WorkflowState) -> dict:
    prices = state["prices"]
    db_path = state["db_path"]
    offline = state["offline"]
    warnings = state["warnings"]
    report = state["report"]
    history = prices if prices is not None else load_prices(db_path, offline, warnings)
    report("data", "completed" if history is not None and not history.empty else "unavailable")
    return {"history": history}


def _analyze(state: WorkflowState) -> dict:
    history = state["history"]
    db_path = state["db_path"]
    warnings = state["warnings"]
    savings_rate = state["savings_rate"]
    report = state["report"]
    try:
        analysis = (
            run_analysis(history, db_path=db_path)
            if history is not None and not history.empty else None
        )
    except ValueError as error:
        analysis = None
        warnings.append(f"Analysis failed: {error}")
    if analysis is None:
        warnings.append("No analysis available; the Decision Agent will propose no action.")
    else:
        live_returns = analysis["provisional_next_return"].where(
            analysis["live_status"].eq("Provisional")
        )
        analysis["predicted_next_return"] = live_returns.combine_first(
            analysis["predicted_next_return"]
        )
    results = to_results(analysis, savings_rate, db_path) if analysis is not None else []
    report("analysis", "completed" if results else "unavailable")
    report("risk", "completed" if results else "unavailable")
    return {"analysis": analysis, "results": results}


def _debate(state: WorkflowState) -> dict:
    results = state["results"]
    debate_settings = state["debate_settings"]
    wording = state["wording"]
    report = state["report"]
    debates = run_debates(results, debate_settings, wording)
    report("debate", "completed" if debates else "skipped")
    ratings = {d.symbol: d.rating for d in debates}
    return {"debates": debates, "ratings": ratings}


def _decide(state: WorkflowState) -> dict:
    if "outcome" in state:
        outcome = revise_blocked_plan(state["outcome"], state["profile"], state["portfolio"])
        return {
            "revision_changed": outcome.plan is not state["plan"],
            "outcome": outcome,
            "plan": outcome.plan,
        }

    analysis = state["analysis"]
    ratings = state["ratings"]
    profile = state["profile"]
    portfolio = state["portfolio"]
    asset_types = state["asset_types"]
    savings_rate = state["savings_rate"]
    report = state["report"]
    plan = make_debate_aware_decisions(analysis, ratings, profile, portfolio,
                                       asset_types=asset_types, savings_rate=savings_rate)
    report("decision", "completed" if plan.status == "PROPOSED" else "no_action")
    return {"plan": plan}


def _check_safety(state: WorkflowState) -> dict:
    previous = state.get("outcome")
    rounds = previous.rounds if previous else []
    outcome = check_plan(
        state["plan"], state["profile"], state["portfolio"],
        state["asset_types"], state["peak"], rounds,
    )
    return {"outcome": outcome}


def _build_output(state: WorkflowState) -> dict:
    outcome = state["outcome"]
    report = state["report"]
    analysis = state["analysis"]
    ratings = state["ratings"]
    results = state["results"]
    profile = state["profile"]
    portfolio = state["portfolio"]
    asset_types = state["asset_types"]
    savings_rate = state["savings_rate"]
    peak = state["peak"]
    debates = state["debates"]
    llm = state["llm"]
    warnings = state["warnings"]
    log = state["log"]
    db_path = state["db_path"]
    report("guard", "halted" if outcome.report.trading_halted else outcome.status.lower())

    # 5. One outside-constraint recommendation (never applied automatically)
    rec, rec_note = None, ""
    if outcome.status == "APPROVED" and analysis is not None:
        rec, rec_note = recommend(analysis, ratings, results, profile, portfolio,
                                  outcome.approved_actions, asset_types, savings_rate, peak)

    facts = build_fact_sheet(profile, portfolio, outcome.plan, outcome, debates, ratings, rec, rec_note)
    text = explain(facts, llm)

    output = DecisionOutput(
        plan=outcome.plan, profile=profile, guard_status=outcome.status,
        approved_actions=outcome.approved_actions, ratings=ratings, analyses=results, debates=debates,
        revisions=outcome.rounds, recommendation=rec, recommendation_note=rec_note,
        explanation=text, fact_sheet=facts, warnings=warnings,
    )

    if log:
        try:
            store.log_run(profile.model_dump(mode="json"), output.model_dump(mode="json"),
                          getattr(llm, "log", []), db_path)
        except Exception as error:
            output.warnings.append(f"Run not logged: {error}")
    return {"output": output}


def build_workflow():
    """Build the executable agent graph used by the CLI and Streamlit."""
    return compile_workflow(
        load_data=_load_data,
        analysis_agent=_analyze,
        debate_and_judge=_debate,
        decision_agent=_decide,
        safety_guard=_check_safety,
        build_output=_build_output,
    )



# ------------------------------------------------------------------ CLI

def print_output(out: DecisionOutput) -> None:
    for note in out.warnings:
        print(f"! {note}")
    print("\n=== Debate ratings ===")
    for d in out.debates:
        print(f"{d.symbol:5} {d.rating:11} Bull {d.bull_score:g} vs Bear {d.bear_score:g} "
              f"({d.rounds_played} rounds, {d.ended_by})")
    print("\n=== Safety Guard ===")
    for r in out.revisions:
        line = f"round {r.round}: {r.status}"
        if r.rule:
            line += f" - {r.blocked_action} broke {r.rule}; revised to {r.revision}"
        print(line)
    print("\n=== Approved actions ===")
    for a in out.approved_actions:
        print(f"{a.action.value:16} {str(a.symbol):8} {money(a.amount):>14}")
    if not out.approved_actions:
        print("(none)")
    print("\n=== Explanation ===")
    print(out.explanation)


def chat_loop(out: DecisionOutput, rerun) -> None:
    history: list[dict] = []
    llm = decision_llm() if llm_client.available() else None
    print("\nAsk about the plan (empty line to quit).")
    while True:
        try:
            question = input("you> ").strip()
        except EOFError:
            return
        if not question:
            return
        answer, intent = answer_question(question, out.fact_sheet, history, llm)
        print(f"agent> {answer}")
        history += [{"role": "user", "text": question}, {"role": "agent", "text": answer}]
        if intent["kind"] != "question":
            if input("you> ").strip().lower() in {"y", "yes"}:
                out = rerun(intent["profile_update"])
                print_output(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="WealthGuard AI orchestrator")
    parser.add_argument("--profile", choices=[r.value for r in RiskLevel], default="moderate")
    parser.add_argument("--goal", help="the user's goal in plain words (overrides --profile)")
    parser.add_argument("--balance", type=float, default=100_000)
    parser.add_argument("--no-llm", action="store_true", help="template text only")
    parser.add_argument("--offline", action="store_true",
                        help="no downloads: use the daily history cached in SQLite")
    parser.add_argument("--prices", type=Path, help="CSV with date,symbol,adjusted_close,daily_return")
    parser.add_argument("--db", type=Path, default=DATABASE_PATH)
    parser.add_argument("--chat", action="store_true", help="ask follow-up questions")
    args = parser.parse_args(argv)

    prices = pd.read_csv(args.prices) if args.prices else None
    common = dict(use_llm=not args.no_llm, balance=args.balance, prices=prices,
                  db_path=args.db, offline=args.offline)
    out = run_pipeline(args.goal or args.profile, **common)
    print_output(out)

    if args.chat:
        current = {"profile": out.profile}

        def rerun(update: dict) -> DecisionOutput:
            current["profile"] = apply_update(current["profile"], update)
            return run_pipeline(current["profile"], **common)

        chat_loop(out, rerun)


def apply_update(profile: UserProfile, update: dict) -> UserProfile:
    """A copy of the profile with a confirmed change (e.g. an accepted recommendation)."""

    changes = {k: (RiskLevel(v) if k == "risk_level" else v) for k, v in update.items()}
    return UserProfile.model_validate({**profile.model_dump(), **changes})


if __name__ == "__main__":
    main(sys.argv[1:])
