
"""Test the main Analysis Agent."""

import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent import analysis_agent


def test_analysis_agent(monkeypatch):

    # Example data
    data = pd.DataFrame({"symbol": ["TEST"]})

    # Example risk results
    risk = pd.DataFrame({
        "symbol": ["TEST"],
        "daily_volatility": [0.02],
        "annual_volatility": [0.30],
        "maximum_drawdown": [0.20]
    })

    # Example prediction results
    forecast = pd.DataFrame({
        "symbol": ["TEST"],
        "best_model": ["Linear Regression"],
        "predicted_next_return": [0.01],
        "mae": [0.005],
        "rmse": [0.007]
    })

    # Replace real functions with our example results
    monkeypatch.setattr(
        analysis_agent, "calculate_risk_metrics",
        lambda data: risk
    )

    monkeypatch.setattr(
        analysis_agent, "forecast_returns",
        lambda data: forecast
    )

    # Run the main Analysis Agent
    results = analysis_agent.analyze_assets(data)

    # Check the results were combined
    assert len(results) == 1
    assert results["symbol"].iloc[0] == "TEST"
    assert results["maximum_drawdown"].iloc[0] == pytest.approx(0.20)
    assert results["predicted_next_return"].iloc[0] == pytest.approx(0.01)


def test_duplicate_assets(monkeypatch):

    data = pd.DataFrame({"symbol": ["TEST"]})

    # Two risk rows with the same symbol
    risk = pd.DataFrame({
        "symbol": ["TEST", "TEST"],
        "annual_volatility": [0.20, 0.30]
    })

    forecast = pd.DataFrame({
        "symbol": ["TEST"],
        "predicted_next_return": [0.01]
    })

    monkeypatch.setattr(
        analysis_agent, "calculate_risk_metrics",
        lambda data: risk
    )

    monkeypatch.setattr(
        analysis_agent, "forecast_returns",
        lambda data: forecast
    )

    # The merge should reject duplicate asset results
    with pytest.raises(pd.errors.MergeError):
        analysis_agent.analyze_assets(data)
