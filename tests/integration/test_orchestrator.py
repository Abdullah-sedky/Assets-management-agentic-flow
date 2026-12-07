"""End to end: prices -> analysis -> debate -> decision -> Safety Guard -> explanation.

Runs offline with synthetic prices, a temporary SQLite file and a fake LLM.
"""

import sqlite3

import pandas as pd
import pytest

from test_analysis_to_decision import synthetic_prices

from wealth_investor.agents.decision_agent import (
    ActionType, DecisionPlan, PortfolioState, ProposedAction, RiskLevel,
)
from wealth_investor.agents.analysis_agent import analysis_agent
from wealth_investor import orchestrator
from wealth_investor.data_agents import store, sync
from wealth_investor.orchestrator import apply_update, profile_for, run_pipeline

TYPES = {"SPY": "market_etf", "QQQ": "growth_etf", "VNQ": "real_estate_etf",
         "GLD": "commodity_etf", "AAPL": "stock"}


def run(user="moderate", **kwargs):
    kwargs.setdefault("use_llm", False)
    return run_pipeline(user, prices=synthetic_prices(), asset_types=TYPES,
                        savings_rate=0.0176, **kwargs)


def test_full_pipeline_offline(tmp_path):
    db = tmp_path / "run.sqlite3"
    progress = []
    out = run(db_path=db, on_progress=lambda stage, status: progress.append((stage, status)))

    assert out.guard_status == "APPROVED"
    assert [stage for stage, _ in progress] == ["data", "analysis", "risk", "debate", "decision", "guard"]
    assert [status for _, status in progress[:4]] == ["completed"] * 4
    assert progress[-1] == ("guard", "approved")
    assert {d.symbol for d in out.debates} == set(TYPES)
    assert out.ratings and out.explanation
    assert sum(a.amount for a in out.approved_actions
               if a.action != ActionType.SELL) <= 100_000
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_goal_text_is_understood(tmp_path):
    out = run("I want growth but can't lose more than 10%", db_path=tmp_path / "r.sqlite3")
    assert out.profile.risk_level == RiskLevel.MODERATE
    assert out.profile.stop_loss == 0.10


@pytest.mark.parametrize("offline", [False, True])
def test_workflow_trains_on_daily_history_saved_by_data_agent(tmp_path, monkeypatch, offline):
    db = tmp_path / "market.sqlite3"
    history = synthetic_prices()
    history["date"] = history["date"].dt.strftime("%Y-%m-%d")
    history["close"] = history["adjusted_close"]
    date = history["date"].max()
    new_rows = history[history["date"] == date]
    store.save_history(history if offline else history[history["date"] < date], db)

    def refresh(path, symbols, now):
        assert not offline
        assert path == db
        store.save_history(new_rows, path)
        return []

    captured = {}
    forecast = analysis_agent.forecast_returns

    def capture_training_data(data):
        captured.update(data.groupby("symbol")["date"].max().to_dict())
        return forecast(data)

    monkeypatch.setattr(sync, "sync_daily", refresh)
    monkeypatch.setattr(analysis_agent, "forecast_returns", capture_training_data)

    out = run_pipeline(
        use_llm=False, offline=offline, asset_types=TYPES, savings_rate=0.0176,
        db_path=db, log=False,
    )

    assert captured == {symbol: date for symbol in TYPES}
    assert {row.symbol: row.as_of for row in out.analyses} == {
        symbol: date for symbol in TYPES
    }


def test_workflow_routes_blocked_plan_back_to_safety_guard(tmp_path, monkeypatch):
    plan = DecisionPlan(
        status="PROPOSED",
        risk_level=RiskLevel.MODERATE,
        risk_aversion=1,
        actions=[ProposedAction(
            action=ActionType.BUY, symbol="SPY", amount=30_000, reason="Test proposal",
        )],
    )
    monkeypatch.setattr(orchestrator, "make_debate_aware_decisions", lambda *a, **kw: plan)

    out = run_pipeline(
        use_llm=False, prices=pd.DataFrame(), asset_types=TYPES,
        savings_rate=0.0176, db_path=tmp_path / "run.sqlite3", log=False,
    )

    assert out.guard_status == "APPROVED"
    assert [entry.status for entry in out.revisions] == ["BLOCKED", "APPROVED"]
    assert out.revisions[0].rule == "TRANSACTION_LIMIT"
    assert [action.amount for action in out.approved_actions] == [20_000]
    assert out.fact_sheet["cash_after_plan"] == "$80,000.00"


def test_analysis_reads_latest_live_bar_from_pipeline_database(tmp_path, monkeypatch):
    db = tmp_path / "live.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("""
            CREATE TABLE market_bars (
                symbol TEXT, interval_seconds INTEGER, window_start TEXT,
                window_end TEXT, close REAL
            )
        """)
        conn.executemany("INSERT INTO market_bars VALUES (?, ?, ?, ?, ?)", [
            ("SPY", 60, "2025-09-01T14:57:00+00:00", "2025-09-01T14:58:00+00:00", 100),
            ("SPY", 60, "2025-09-02T14:57:00+00:00", "2025-09-02T14:58:00+00:00", 103),
            ("QQQ", 60, "2025-09-01T14:57:00+00:00", "2025-09-01T14:58:00+00:00", 200),
        ])
    now = pd.Timestamp("2025-09-02T15:00:00+00:00")
    monkeypatch.setattr(pd.Timestamp, "now", lambda tz=None: now)
    prices = synthetic_prices()
    prices["close"] = prices["adjusted_close"]
    daily_forecasts = orchestrator.run_analysis(prices, db_path=db).set_index(
        "symbol"
    )["predicted_next_return"]
    make_decisions = orchestrator.make_debate_aware_decisions

    def check_decision_inputs(analysis, *args, **kwargs):
        by_symbol = analysis.set_index("symbol")
        assert by_symbol.at["SPY", "predicted_next_return"] == pytest.approx(
            by_symbol.at["SPY", "provisional_next_return"]
        )
        for symbol in ("QQQ", "AAPL"):
            assert by_symbol.at[symbol, "predicted_next_return"] == pytest.approx(
                daily_forecasts[symbol]
            )
        return make_decisions(analysis, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "make_debate_aware_decisions", check_decision_inputs)

    out = run_pipeline("moderate", prices=prices, asset_types=TYPES, savings_rate=0.0176,
                       use_llm=False, db_path=db)

    rows = {item.symbol: item for item in out.analyses}
    assert rows["SPY"].last_stored_price == 103
    assert rows["SPY"].live_status == "Provisional"
    assert rows["SPY"].provisional_next_return is not None
    assert rows["SPY"].predicted_next_return == pytest.approx(rows["SPY"].provisional_next_return)
    assert rows["QQQ"].live_status == "Stale / invalid time"
    assert rows["QQQ"].provisional_next_return is None
    assert rows["AAPL"].live_status == "No saved price"


def test_halted_portfolio_proposes_nothing(tmp_path):
    out = run(portfolio=PortfolioState(cash=100_000, trading_halted=True),
              db_path=tmp_path / "r.sqlite3")
    assert out.approved_actions == []
    assert out.recommendation is None


def test_llm_explanation_with_invented_numbers_falls_back(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")

    def fake_chat(provider, model, system, user):
        return "You will surely earn 77% this year."

    out = run(use_llm=True, chat_fn=fake_chat, db_path=tmp_path / "r.sqlite3")
    assert "77%" not in out.explanation
    assert all("77%" not in t.text for d in out.debates for t in d.transcript)


def test_accepted_recommendation_re_runs_with_the_relaxed_profile(tmp_path):
    db = tmp_path / "r.sqlite3"
    conservative = profile_for("conservative", 100_000)
    first = run(conservative, db_path=db)

    update = (first.recommendation.profile_update if first.recommendation
              else {"risk_level": "moderate"})
    second = run(apply_update(first.profile, update), db_path=db)

    changed = {k for k in update if getattr(second.profile, k) != getattr(first.profile, k)}
    assert changed == set(update)
    assert second.guard_status in {"APPROVED", "HALTED"}
