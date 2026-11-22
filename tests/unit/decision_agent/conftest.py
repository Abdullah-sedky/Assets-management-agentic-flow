"""Shared example data for the Decision Agent tests."""

import pandas as pd
import pytest

from wealth_investor.agents.decision_agent import UserProfile


ASSET_TYPES = {
    "SPY": "market_etf",
    "QQQ": "growth_etf",
    "VNQ": "real_estate_etf",
    "GLD": "commodity_etf",
    "AAPL": "stock",
}

SAVINGS_RATE = 0.0176


@pytest.fixture
def analysis():
    """Example Analysis Agent output (same columns as analyze_assets)."""

    return pd.DataFrame({
        "symbol": ["SPY", "QQQ", "VNQ", "GLD", "AAPL"],
        "best_model": ["Linear Regression"] * 5,
        "predicted_next_return": [0.0004, 0.0006, 0.0002, 0.0005, 0.0008],
        "mae": [0.008, 0.010, 0.009, 0.007, 0.013],
        "rmse": [0.011, 0.013, 0.012, 0.009, 0.017],
        "daily_volatility": [0.010, 0.014, 0.013, 0.009, 0.018],
        "annual_volatility": [0.16, 0.22, 0.20, 0.15, 0.28],
        "maximum_drawdown": [0.10, 0.15, 0.18, 0.08, 0.22],
    })


@pytest.fixture
def sara():
    """The presentation's user, in USD."""

    return UserProfile(
        balance=100_000,
        risk_level="moderate",
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
        allowed_categories=["stocks", "property_funds", "savings"],
    )


@pytest.fixture
def asset_types():
    return dict(ASSET_TYPES)


@pytest.fixture
def savings_rate():
    return SAVINGS_RATE
