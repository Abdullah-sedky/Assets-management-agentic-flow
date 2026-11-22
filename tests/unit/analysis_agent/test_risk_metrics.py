
"""Test the risk calculations."""

import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent.risk_metrics import calculate_risk_metrics


def test_risk_calculations():

    # Create simple example stock data
    data = pd.DataFrame({
        "date": [
            "2024-01-01", "2024-01-02",
            "2024-01-03", "2024-01-04"
        ],
        "symbol": ["TEST"] * 4,
        "adjusted_close": [100, 120, 90, 110],
        "daily_return": [None, 0.20, -0.25, 110 / 90 - 1]
    })

    # Run our risk function
    results = calculate_risk_metrics(data)

    # Biggest drop: from 120 to 90 = 25%
    assert results["maximum_drawdown"].iloc[0] == pytest.approx(0.25)

    # Check that volatility was calculated
    assert results["daily_volatility"].iloc[0] > 0
    assert results["annual_volatility"].iloc[0] > 0


def test_missing_columns():

    # Create data without required columns
    data = pd.DataFrame({
        "symbol": ["TEST"],
        "adjusted_close": [100]
    })

    # Our function should reject this data
    with pytest.raises(ValueError, match="Missing columns"):
        calculate_risk_metrics(data)
