
"""Use machine learning to predict investment returns."""

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


def forecast_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Compare two models and predict the next return for each asset."""

    # Check that we have the columns we need
    required = {"date", "symbol", "daily_return"}

    if not required.issubset(data.columns):
        raise ValueError(
            f"Missing columns: {sorted(required - set(data.columns))}"
        )

    results = []

    # Analyze each investment separately
    for symbol, asset in data.groupby("symbol"):

        asset = asset.sort_values("date").copy()

        # Get daily returns
        returns = pd.to_numeric(
            asset["daily_return"], errors="coerce"
        )

        # Use the last i daily returns to predict the next day
        #to be adjusted 
        for i in range(5):
            asset[f"return_day_{i}"] = returns.shift(i)

        # The return we want to predict
        asset["next_return"] = returns.shift(-1)
        asset["target_date"] = asset["date"].shift(-1)

        # The i inputs used by our models
        features = [f"return_day_{i}" for i in range(5)]

        # Remove rows with missing training values
        history = asset.dropna(
            subset=features + ["next_return"]
        )

        if len(history) < 40:
            raise ValueError(f"Not enough data for {symbol}")

        # Use 80% for training and 20% for testing
        split = int(len(history) * 0.80)

        train = history.iloc[:split]
        test = history.iloc[split:]

        X_train = train[features]
        y_train = train["next_return"]

        X_test = test[features]
        y_test = test["next_return"]

        # Create our two machine learning models
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                min_samples_leaf=3,
                random_state=42
            ),
        }

        scores = []

        # Train and test both models
        for name, model in models.items():

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            # Calculate prediction mistakes
            mae = mean_absolute_error(y_test, predictions)
            rmse = np.sqrt(
                mean_squared_error(y_test, predictions)
            )

            scores.append({
                "model": name,
                "mae": float(mae),
                "rmse": float(rmse),
            })

        # Choose the model with the lowest test RMSE
        best = min(scores, key=lambda x: x["rmse"])

        best_model = models[best["model"]]

        # Train the selected model using all known returns
        best_model.fit(
            history[features],
            history["next_return"]
        )

        # Predict the return after the last available date
        latest = asset[features].tail(1)

        if latest.isna().any().any():
            raise ValueError(f"Missing latest returns for {symbol}")

        next_prediction = best_model.predict(latest)[0]

        # Save the results
        results.append({
            "symbol": symbol,
            "best_model": best["model"],
            "predicted_next_return": float(next_prediction),
            "mae": best["mae"],
            "rmse": best["rmse"],
            "training_start": history["target_date"].iloc[0],
            "training_through": history["target_date"].iloc[-1],
        })

    return pd.DataFrame(results)


# Run this part only when opening this file directly
if __name__ == "__main__":

    # Read the processed data from the Data Agent
    data = pd.read_csv(
        "data/processed/market_data_poc_2024.csv"
    )

    # Run our predictions
    results = forecast_returns(data)

    # Show percentages instead of decimals
    display = results.copy()

    for column in ["predicted_next_return", "mae", "rmse"]:
        display[column] = display[column].map(
            lambda x: f"{x:.2%}"
        )

    print(display.to_string(index=False))
