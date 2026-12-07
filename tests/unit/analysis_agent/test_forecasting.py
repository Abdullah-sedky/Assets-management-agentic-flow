
"""Test the forecasting models."""

import numpy as np
import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent.forecasting import forecast_returns


def test_forecasting():

    # Create 100 days of example returns
    days = pd.date_range("2024-01-01", periods=100, freq="B")

    returns = [
        None if i == 0 else 0.01 * np.sin(i / 5)
        for i in range(100)
    ]

    data = pd.DataFrame({
        "date": days,
        "symbol": ["TEST"] * 100,
        "daily_return": returns
    })

    # Run the forecasting function
    results = forecast_returns(data)

    # Check that we got one result
    assert len(results) == 1

    # Check that a model was selected
    assert results["best_model"].iloc[0] in [
        "Linear Regression", "Random Forest"
    ]

    # Check that prediction and errors are valid numbers
    assert np.isfinite(results["predicted_next_return"].iloc[0])
    assert np.isfinite(results["mae"].iloc[0])
    assert np.isfinite(results["rmse"].iloc[0])

    # Errors cannot be negative
    assert results["mae"].iloc[0] >= 0
    assert results["rmse"].iloc[0] >= 0
    assert results["training_start"].iloc[0] == days[6]
    assert results["training_through"].iloc[0] == days[-1]


def test_not_enough_data():

    # Create only 10 days of data
    data = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=10),
        "symbol": ["TEST"] * 10,
        "daily_return": [0.01] * 10
    })

    # Our model should reject very small datasets
    with pytest.raises(ValueError, match="Not enough data"):
        forecast_returns(data)
