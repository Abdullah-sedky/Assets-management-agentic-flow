"""Coordinate historical analysis, live scenarios, and CLI refreshes."""

import argparse
import time
from pathlib import Path

import pandas as pd

from .data_sources import load_database_updates, load_historical_data
from .display import print_results
from .forecasting import forecast_returns
from .live_forecasting import (
    add_provisional_live_forecasts,
)
from .risk_metrics import calculate_risk_metrics


def analyze_assets(data: pd.DataFrame) -> pd.DataFrame:
    """Preserve the existing tested forecasting + risk interface."""
    forecasts = forecast_returns(data)
    risks = calculate_risk_metrics(data)
    return pd.merge(forecasts, risks, on="symbol", validate="one_to_one")


def run_analysis(history: pd.DataFrame | None = None, *, db_path: Path | None = None) -> pd.DataFrame:
    """Run daily models, then produce live next-session scenario estimates."""
    if history is None:
        history = load_historical_data(db_path)
    if history.empty:
        raise ValueError("No completed daily prices are available for training")
    results = analyze_assets(history)
    live_prices, news = load_database_updates(db_path)
    results = results.merge(live_prices, on="symbol", how="left")
    results = results.merge(news, on="symbol", how="left")
    last_dates = history.groupby("symbol")["date"].max()
    results["history_through"] = results["symbol"].map(last_dates)
    return add_provisional_live_forecasts(results, history)


def main() -> None:
    parser = argparse.ArgumentParser(description="WealthGuard Analysis Agent")
    parser.add_argument("--offline", action="store_true", help="Use saved daily history without downloading")
    parser.add_argument("--watch", action="store_true", help="Refresh automatically")
    parser.add_argument("--interval", type=int, default=60,
                        help="Seconds between SQLite refreshes (default 60)")
    parser.add_argument("--history-refresh-minutes", type=int, default=30,
                        help="Minutes between historical daily checks (default 30)")
    args = parser.parse_args()
    if args.interval < 10 or args.history_refresh_minutes < 1:
        parser.error("--interval must be >= 10 and --history-refresh-minutes >= 1")

    last_history_fetch = float("-inf")
    try:
        while True:
            now = time.monotonic()
            refresh = not args.offline and now - last_history_fetch >= args.history_refresh_minutes * 60
            warnings: list[str] = []
            history = load_historical_data(refresh=refresh, warnings=warnings)
            if refresh:
                last_history_fetch = now
            for warning in warnings:
                print(warning)

            results = run_analysis(history)
            print(f"\nRefresh at {pd.Timestamp.now(tz='America/New_York'):%Y-%m-%d %H:%M:%S} New York")
            print_results(results)
            if not args.watch:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nAnalysis watch stopped.")


if __name__ == "__main__":
    main()
