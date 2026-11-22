
"""Calculate how much each investment changes and how much it can drop."""

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Give this function a table of investment data, and it will return a new table containing risk measurements.
def calculate_risk_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate how much each investment goes up and down
    and its biggest drop from a previous high price.
    """

    # Check that we have all the columns we need
    required = {"date", "symbol", "adjusted_close", "daily_return"}

    if not required.issubset(data.columns):
        raise ValueError(
            f"Missing columns: {sorted(required - set(data.columns))}"
        )

    # Store the final results for each investment
    results = []

    # Go through each investment one by one
    for symbol, asset in data.groupby("symbol"):

        # Put the dates in the correct order
        asset = asset.sort_values("date")

        # Get the prices and daily returns
        prices = pd.to_numeric(asset["adjusted_close"])
        returns = pd.to_numeric(asset["daily_return"]).dropna()

        # Make sure we have enough valid data
        if len(returns) < 2 or prices.isna().any() or (prices <= 0).any():
            raise ValueError(f"Insufficient or invalid data for {symbol}")

        # 1. Check how much daily returns change
        daily_volatility = returns.std()

        # 2. Estimate how much returns change over one year
        annual_volatility = daily_volatility * np.sqrt(TRADING_DAYS)

        # 3. Find the highest price reached up to each day
        peak = prices.cummax()

        # 4. Calculate how far the price dropped from that high
        drawdown = (peak - prices) / peak

        # 5. Find the biggest drop
        max_drawdown = drawdown.max()

        # Save this investment's results
        results.append({
            "symbol": symbol,
            "daily_volatility": float(daily_volatility),
            "annual_volatility": float(annual_volatility),
            "maximum_drawdown": float(max_drawdown),
        })

    # Return all results as a table
    return pd.DataFrame(results)

if __name__ == "__main__":

    # Read the processed data from the Data Agent
    data = pd.read_csv("data/processed/market_data_poc_2024.csv")

    # Calculate the risks
    results = calculate_risk_metrics(data)

    # Show the numbers as percentages
    for column in ["daily_volatility", "annual_volatility", "maximum_drawdown"]:
        results[column] = results[column].map(lambda x: f"{x:.2%}")

    # Print the results
    print(results.to_string(index=False))