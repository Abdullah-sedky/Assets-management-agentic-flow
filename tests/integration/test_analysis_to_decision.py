"""Run the real Analysis Agent, then feed its output to the Decision Agent."""

import numpy as np
import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent import analyze_assets
from wealth_investor.agents.decision_agent import (
    SAVINGS,
    ActionType,
    UserProfile,
    make_decisions,
)


def synthetic_prices(days=150, seed=7):
    """Random daily prices for the five configured assets."""

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", periods=days)
    rows = []

    for symbol, drift, vol in [
        ("SPY", 0.0004, 0.010),
        ("QQQ", 0.0006, 0.014),
        ("VNQ", 0.0002, 0.013),
        ("GLD", 0.0003, 0.009),
        ("AAPL", 0.0007, 0.018),
    ]:
        returns = rng.normal(drift, vol, days)
        prices = 100 * np.cumprod(1 + returns)

        rows.append(pd.DataFrame({
            "date": dates,
            "symbol": symbol,
            "adjusted_close": prices,
            "daily_return": pd.Series(prices).pct_change().to_numpy(),
        }))

    return pd.concat(rows, ignore_index=True)


def test_analysis_output_feeds_decision_agent():

    analysis = analyze_assets(synthetic_prices())

    sara = UserProfile(
        balance=100_000,
        risk_level="moderate",
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
    )

    plan = make_decisions(analysis, sara)

    # The plan is complete and keeps every rule
    assert plan.status in ("PROPOSED", "NO_ACTION")
    assert plan.cash_left >= 0
    assert sum(plan.target_values.values()) + plan.cash_left == pytest.approx(100_000)

    for symbol, value in plan.target_values.items():
        assert value <= 0.40 * 100_000 + 0.01

    for action in plan.actions:
        assert action.reason
        if action.action == ActionType.BUY:
            assert action.amount <= 20_000 + 0.01
            assert action.symbol != "GLD"  # commodities not allowed
        if action.action == ActionType.MOVE_TO_SAVINGS:
            assert action.symbol == SAVINGS
