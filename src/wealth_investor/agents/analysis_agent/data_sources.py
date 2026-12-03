"""Read historical prices and Norhan's live SQLite data (read-only)."""

import sqlite3
from datetime import time as clock_time
from pathlib import Path

import pandas as pd
import yfinance as yf
from wealth_investor.common.config import DATABASE_PATH

SYMBOLS = ["SPY", "QQQ", "VNQ", "GLD", "AAPL"]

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


def load_database_updates(db_path: Path | None = None):
    """Read the latest saved price bar and news sentiment per symbol."""
    path = Path(DATABASE_PATH if db_path is None else db_path).resolve()
    live_prices = pd.DataFrame(columns=["symbol", "last_stored_price", "price_time"])
    news = pd.DataFrame(columns=["symbol", "news_count", "avg_news_sentiment"])
    if not path.is_file():
        return live_prices, news

    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=10) as db:
        tables = {row[0] for row in db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
        if "market_bars" in tables:
            live_prices = pd.read_sql_query(
                """
                SELECT symbol, close AS last_stored_price, window_end AS price_time
                FROM (
                    SELECT symbol, close, window_end,
                           ROW_NUMBER() OVER (
                               PARTITION BY symbol
                               ORDER BY window_end DESC, interval_seconds, window_start DESC
                           ) AS bar_rank
                    FROM market_bars
                )
                WHERE bar_rank = 1
                """, db
            )
        if "financial_news" in tables:
            news = pd.read_sql_query(
                """
                SELECT symbol, COUNT(*) AS news_count,
                       AVG(sentiment_score) AS avg_news_sentiment
                FROM financial_news
                GROUP BY symbol
                """, db
            )

    return live_prices, news

