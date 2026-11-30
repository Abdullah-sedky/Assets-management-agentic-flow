"""One full round: prices -> Analysis Agent -> Decision Agent -> Safety Guard."""

import numpy as np
import pandas as pd
import pytest

from wealth_investor.agents.decision_agent import (
    SAVINGS,
    ActionType,
    PortfolioState,
    UserProfile,
)
from wealth_investor.agents.safety_guard import GuardStatus
from wealth_investor.pipeline import run_pipeline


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


@pytest.fixture
def sara():
    return UserProfile(
        balance=100_000,
        risk_level="moderate",
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
    )


def test_full_round_returns_an_approved_plan_that_keeps_every_rule(sara):
    result = run_pipeline(synthetic_prices(), sara)

    assert result.status == GuardStatus.APPROVED
    assert result.analysis is not None
    assert result.approved_actions

    for action in result.approved_actions:
        assert action.symbol != "GLD"  # commodities are not allowed
        if action.action == ActionType.BUY:
            assert action.amount <= 20_000 + 0.01
        if action.action == ActionType.MOVE_TO_SAVINGS:
            assert action.symbol == SAVINGS


def test_a_falling_portfolio_halts_trading(sara):
    portfolio = PortfolioState(cash=88_000)

    result = run_pipeline(synthetic_prices(), sara, portfolio, peak_value=100_000)

    assert result.status == GuardStatus.HALTED
    assert result.trading_halted is True
    assert result.approved_actions == []
    assert result.peak_value == 100_000


def test_peak_value_only_goes_up(sara):
    rising = run_pipeline(synthetic_prices(), sara, PortfolioState(cash=120_000), peak_value=100_000)
    falling = run_pipeline(synthetic_prices(), sara, PortfolioState(cash=95_000), peak_value=100_000)

    assert rising.peak_value == 120_000
    assert falling.peak_value == 100_000


def test_bad_prices_give_no_action_not_a_crash(sara):
    broken = pd.DataFrame({"symbol": ["SPY"], "price": [100.0]})

    result = run_pipeline(broken, sara)

    assert result.analysis is None
    assert "Missing columns" in result.analysis_error
    assert result.plan.status == "NO_ACTION"
    assert result.approved_actions == []


def test_halted_flag_on_the_portfolio_is_respected(sara):
    portfolio = PortfolioState(cash=100_000, trading_halted=True)

    result = run_pipeline(synthetic_prices(), sara, portfolio)

    assert result.status == GuardStatus.APPROVED  # NO_ACTION always passes
    assert result.plan.status == "NO_ACTION"
    assert result.trading_halted is True
    assert result.approved_actions == []
