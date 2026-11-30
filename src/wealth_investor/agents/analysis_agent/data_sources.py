"""Read historical prices and Norhan's live SQLite data (read-only)."""

import sqlite3
from datetime import time as clock_time
from pathlib import Path

import pandas as pd
import yfinance as yf

SYMBOLS = ["SPY", "QQQ", "VNQ", "GLD", "AAPL"]
DATABASE_PATH = Path("data/live/market_data.sqlite3")

def load_historical_data() -> pd.DataFrame:
    """Download completed daily sessions; retain raw closes for live comparisons."""
    now_ny = pd.Timestamp.now(tz="America/New_York")
    today = now_ny.strftime("%Y-%m-%d")
    # Ignore today's possibly incomplete vendor daily candle before 6 PM NY.
    latest_allowed = (
        today if now_ny.time() >= clock_time(18, 0)
        else (now_ny - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    )
    end_exclusive = (now_ny + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames = []

    for symbol in SYMBOLS:
        source = yf.Ticker(symbol).history(
            start="2023-01-01", end=end_exclusive,
            interval="1d", auto_adjust=False, actions=False
        )
        if source.empty or not {"Close", "Adj Close"}.issubset(source.columns):
            raise ValueError(f"Missing historical daily close prices for {symbol}")

        frame = pd.DataFrame({
            "date": source.index.strftime("%Y-%m-%d"),
            "symbol": symbol,
            "close": source["Close"].to_numpy(),
            "adjusted_close": source["Adj Close"].to_numpy(),
        })
        frame = frame[frame["date"] <= latest_allowed].copy()
        for column in ("close", "adjusted_close"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["close", "adjusted_close"])
        frame = frame[(frame["close"] > 0) & (frame["adjusted_close"] > 0)]
        frame = frame.sort_values("date").drop_duplicates("date", keep="last")
        frame["daily_return"] = frame["adjusted_close"].pct_change(
            fill_method=None
        )
        if len(frame) < 50:
            raise ValueError(f"Not enough completed daily prices for {symbol}")
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def load_database_updates():
    """Read latest 60-second price bar and stored news sentiment per symbol."""
    if not DATABASE_PATH.is_file():
        raise FileNotFoundError(f"Data Agent database not found: {DATABASE_PATH}")

    with sqlite3.connect(DATABASE_PATH, timeout=10) as db:
        live_prices = pd.read_sql_query(
            """
            SELECT b.symbol, b.close AS last_stored_price,
                   b.window_end AS price_time
            FROM market_bars AS b
            JOIN (
                SELECT symbol, MAX(window_end) AS latest_window
                FROM market_bars
                WHERE interval_seconds = 60
                GROUP BY symbol
            ) AS latest
              ON b.symbol = latest.symbol
             AND b.window_end = latest.latest_window
            WHERE b.interval_seconds = 60
            """, db
        )
        news = pd.read_sql_query(
            """
            SELECT symbol, COUNT(*) AS news_count,
                   AVG(sentiment_score) AS avg_news_sentiment
            FROM financial_news
            GROUP BY symbol
            """, db
        )

    live_prices = live_prices.sort_values(
        "price_time", ascending=False
    ).drop_duplicates("symbol", keep="first")
    return live_prices, news

