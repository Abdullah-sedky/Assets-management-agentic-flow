"""Create provisional next-session return scenarios from intraday prices."""

from datetime import time as clock_time

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

LIVE_MAX_AGE_MINUTES = 10

def provisional_next_session_forecast(
    completed_history: pd.DataFrame, live_day_return: float, model_name: str
) -> float:
    """Predict *after* the current session using a live return scenario.

    Only completed daily observations are training examples. The current
    partial-day return is used solely as an inference feature, NEVER a label.
    """
    returns = (completed_history.sort_values("date")["daily_return"]
               .dropna().astype(float).reset_index(drop=True))
    if len(returns) < 40:
        raise ValueError("Insufficient daily returns for a provisional forecast")

    # Exactly five return lags, matching the existing daily forecasting setup.
    feature_names = [f"return_day_{i}" for i in range(5)]
    lag_columns = {
        feature_names[i]: returns.shift(i) for i in range(5)
    }
    samples = pd.DataFrame(lag_columns)
    samples["target"] = returns.shift(-1)
    samples = samples.dropna()

    if model_name == "Random Forest":
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    elif model_name == "Linear Regression":
        model = LinearRegression()
    else:
        raise ValueError(f"Unknown forecasting model: {model_name}")

    model.fit(samples[feature_names], samples["target"])
    # Live day is the newest return; four previous COMPLETED days follow.
    features = [float(live_day_return)] + returns.iloc[-4:][::-1].tolist()
    input_row = pd.DataFrame([features], columns=feature_names)
    return float(model.predict(input_row)[0])


def add_provisional_live_forecasts(
    results: pd.DataFrame, history: pd.DataFrame
) -> pd.DataFrame:
    """Estimate next-session returns from fresh regular-session snapshots."""
    results = results.copy()
    results["live_day_change"] = float("nan")
    results["provisional_next_return"] = float("nan")
    results["live_status"] = "No saved price"
    now_utc = pd.Timestamp.now(tz="UTC")

    for i, asset in results.iterrows():
        price = asset.get("last_stored_price")
        raw_time = asset.get("price_time")
        if pd.isna(price) or pd.isna(raw_time):
            continue
        bar_utc = pd.to_datetime(raw_time, errors="coerce", utc=True)
        if pd.isna(bar_utc):
            results.at[i, "live_status"] = "Invalid timestamp"
            continue
        age = now_utc - bar_utc
        if age > pd.Timedelta(minutes=LIVE_MAX_AGE_MINUTES) or age < -pd.Timedelta(minutes=2):
            results.at[i, "live_status"] = "Stale / invalid time"
            continue
        bar_ny = bar_utc.tz_convert("America/New_York")
        if not (clock_time(9, 30) <= bar_ny.time() <= clock_time(16, 0)):
            results.at[i, "live_status"] = "Outside regular session"
            continue
        symbol_history = history[history["symbol"] == asset["symbol"]]
        session_date = bar_ny.tz_localize(None).normalize()
        history_dates = pd.to_datetime(symbol_history["date"])
        if history_dates.max() >= session_date:
            results.at[i, "live_status"] = "Session already in history"
            continue
        previous_sessions = symbol_history[
            history_dates < session_date
        ].sort_values("date")
        if len(previous_sessions) < 40:
            results.at[i, "live_status"] = "Insufficient history"
            continue

        previous_raw_close = pd.to_numeric(
            previous_sessions.iloc[-1].get("close"), errors="coerce"
        )
        if pd.isna(previous_raw_close) or previous_raw_close <= 0:
            results.at[i, "live_status"] = "No previous closing price"
            continue
        live_day_return = float(price) / previous_raw_close - 1.0
        results.at[i, "live_day_change"] = live_day_return
        results.at[i, "provisional_next_return"] = (
            provisional_next_session_forecast(
                previous_sessions, live_day_return, asset["best_model"]
            )
        )
        results.at[i, "live_status"] = "Provisional"

    return results
