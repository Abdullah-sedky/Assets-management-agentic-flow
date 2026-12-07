"""Read the Data Agent's completed daily history and live SQLite updates."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from wealth_investor.common.config import DATABASE_PATH, SYMBOLS
from wealth_investor.data_agents import store, sync


def load_historical_data(
    db_path: Path | None = None, *, refresh: bool = True,
    warnings: list[str] | None = None,
) -> pd.DataFrame:
    """Refresh through the Data Agent, then read the shared daily training data."""
    path = DATABASE_PATH if db_path is None else db_path
    if refresh:
        try:
            results = sync.sync_daily(path, SYMBOLS, datetime.now(timezone.utc))
        except Exception as error:
            if warnings is not None:
                warnings.append(f"Daily data sync failed ({type(error).__name__}); using saved history.")
        else:
            if warnings is not None:
                failed = [result.symbol for result in results if result.status == "error"]
                if failed:
                    warnings.append(
                        f"Daily data sync failed for {', '.join(failed)}; using their saved history."
                    )
    return store.load_history(path)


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

