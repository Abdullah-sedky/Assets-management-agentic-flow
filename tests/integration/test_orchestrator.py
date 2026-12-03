"""End to end: prices -> analysis -> debate -> decision -> Safety Guard -> explanation.

Runs offline with synthetic prices, a temporary SQLite file and a fake LLM.
"""

import sqlite3

import pandas as pd
import pytest

from test_analysis_to_decision import synthetic_prices

from wealth_investor.agents.decision_agent import ActionType, PortfolioState, RiskLevel
from wealth_investor import orchestrator
from wealth_investor.orchestrator import apply_update, profile_for, run_pipeline

TYPES = {"SPY": "market_etf", "QQQ": "growth_etf", "VNQ": "real_estate_etf",
         "GLD": "commodity_etf", "AAPL": "stock"}


def run(user="moderate", **kwargs):
    kwargs.setdefault("use_llm", False)
    return run_pipeline(user, prices=synthetic_prices(), asset_types=TYPES,
                        savings_rate=0.0176, **kwargs)


def test_full_pipeline_offline(tmp_path):
    db = tmp_path / "run.sqlite3"
    out = run(db_path=db)

    assert out.guard_status == "APPROVED"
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
