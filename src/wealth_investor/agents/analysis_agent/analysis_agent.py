
"""Connect risk analysis and return predictions."""

import pandas as pd

from .risk_metrics import calculate_risk_metrics
from .forecasting import forecast_returns


def analyze_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Get risk and prediction results for every investment."""

    # Calculate risk for each investment
    risk_results = calculate_risk_metrics(data)

    # Predict the next return for each investment
    forecast_results = forecast_returns(data)

    # Combine both results into one table
    results = pd.merge(
        forecast_results,
        risk_results,
        on="symbol",
        validate="one_to_one"
    )

    # Return the final analysis
    return results


if __name__ == "__main__":

    # Read the cleaned data from the Data Agent
    data = pd.read_csv(
        "data/processed/market_data_poc_2024.csv"
    )

    # Run the Analysis Agent
    results = analyze_assets(data)

    # Make a copy to show percentages
    display = results.copy()

    columns = [
        "predicted_next_return",
        "mae",
        "rmse",
        "daily_volatility",
        "annual_volatility",
        "maximum_drawdown"
    ]

    # Show decimals as percentages
    for column in columns:
        display[column] = display[column].map(
            lambda x: f"{x:.2%}"
        )

    # Print the final results
    print(display.to_string(index=False))
