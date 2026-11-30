"""Readable terminal tables for the Analysis Agent."""

import pandas as pd

def print_results(results: pd.DataFrame) -> None:
    """Keep side-by-side comparisons in three readable terminal tables."""
    forecasts = pd.DataFrame({
        "Asset": results["symbol"],
        "Best Model": results["best_model"],
        "Daily Forecast": results["predicted_next_return"].map(
            lambda x: f"{x:+.2%}"
        ),
        "Live Next Session*": results["provisional_next_return"].map(
            lambda x: f"{x:+.2%}" if pd.notna(x) else "N/A"
        ),
        "MAE": results["mae"].map(lambda x: f"{x:.2%}"),
        "RMSE": results["rmse"].map(lambda x: f"{x:.2%}"),
    })
    risks = pd.DataFrame({
        "Asset": results["symbol"],
        "Daily Vol": results["daily_volatility"].map(lambda x: f"{x:.2%}"),
        "Annual Vol": results["annual_volatility"].map(lambda x: f"{x:.2%}"),
        "Max Drawdown": results["maximum_drawdown"].map(
            lambda x: f"{x:.2%}"
        ),
    })
    live = pd.DataFrame({
        "Asset": results["symbol"],
        "Stored Price": results["last_stored_price"].map(
            lambda x: f"${x:.2f}" if pd.notna(x) else "N/A"
        ),
        "Today So Far": results["live_day_change"].map(
            lambda x: f"{x:+.2%}" if pd.notna(x) else "N/A"
        ),
        "News": results["news_count"].fillna(0).astype(int),
        "Sentiment": results["avg_news_sentiment"].map(
            lambda x: f"{x:+.3f}" if pd.notna(x) else "N/A"
        ),
        "Live Status": results["live_status"],
    })

    print("\n========== FORECASTING RESULTS ==========")
    print(forecasts.to_string(index=False))
    print("\n========== RISK ANALYSIS ==========")
    print(risks.to_string(index=False))
    print("\n========== SQLITE LIVE DATA ==========")
    print(live.to_string(index=False))
    print("\n========== HISTORICAL DATA THROUGH ==========")
    print(results[["symbol", "history_through"]].to_string(index=False))
    print("\n*Live Next Session is a PROVISIONAL what-if estimate, not a completed-day forecast.")
    print(" The partial-day move is based on raw closes; corporate actions may distort it.")
    print(" MAE and RMSE evaluate the historical daily model, NOT this live scenario.")
