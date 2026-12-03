"""Package the Analysis Agent's output as one AnalysisResult per symbol.

New file; the existing Analysis code is called, never changed. Adds news
sentiment, fundamentals, social sentiment and the savings rate from SQLite.
Missing sources become None (e.g. GLD has no P/E or dividend).
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date
from pathlib import Path

import pandas as pd

from wealth_investor.common.config import DATABASE_PATH
from wealth_investor.common.schemas import AnalysisResult

PERIODS_PER_YEAR = 252


def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _read(db_path: Path, query: str) -> pd.DataFrame:
    if not Path(db_path).is_file():
        return pd.DataFrame()
    try:
        with sqlite3.connect(db_path, timeout=10) as conn:
            return pd.read_sql_query(query, conn)
    except (sqlite3.Error, pd.errors.DatabaseError):
        return pd.DataFrame()  # table missing: the source is simply unavailable


def _by_symbol(frame: pd.DataFrame) -> dict[str, dict]:
    return {} if frame.empty else frame.set_index("symbol").to_dict("index")


def read_news(db_path: Path) -> dict[str, dict]:
    return _by_symbol(_read(db_path, """
        SELECT symbol, COUNT(*) AS news_count, AVG(sentiment_score) AS avg_news_sentiment
        FROM financial_news GROUP BY symbol"""))


def read_fundamentals(db_path: Path) -> dict[str, dict]:
    return _by_symbol(_read(db_path, """
        SELECT f.symbol, f.trailing_pe, f.dividend_yield FROM fundamentals f
        JOIN (SELECT symbol, MAX(fetched_at) AS m FROM fundamentals GROUP BY symbol) l
          ON f.symbol = l.symbol AND f.fetched_at = l.m"""))


def read_social(db_path: Path) -> dict[str, dict]:
    return _by_symbol(_read(db_path, """
        SELECT s.symbol, s.score, s.source FROM social_sentiment s
        JOIN (SELECT symbol, MAX(fetched_at) AS m FROM social_sentiment GROUP BY symbol) l
          ON s.symbol = l.symbol AND s.fetched_at = l.m"""))


def to_results(analysis: pd.DataFrame, savings_rate: float,
               db_path: Path = DATABASE_PATH, as_of: str | None = None) -> list[AnalysisResult]:
    """Build AnalysisResult rows from an analysis table (analyze_assets / run_analysis)."""

    if analysis is None or analysis.empty:
        return []

    as_of = as_of or date.today().isoformat()
    news = {} if "avg_news_sentiment" in analysis.columns else read_news(db_path)
    fundamentals = read_fundamentals(db_path)
    social = read_social(db_path)
    results = []

    for row in analysis.to_dict("records"):
        symbol = row["symbol"]
        pred = _num(row.get("predicted_next_return"))
        rmse = _num(row.get("rmse"))
        vol = _num(row.get("annual_volatility"))
        drawdown = _num(row.get("maximum_drawdown", row.get("max_drawdown")))
        if None in (pred, rmse, vol, drawdown):
            continue  # not enough numbers to reason about this asset

        n = news.get(symbol, {})
        sentiment = _num(row.get("avg_news_sentiment", n.get("avg_news_sentiment")))
        count = _num(row.get("news_count", n.get("news_count"))) or 0
        f = fundamentals.get(symbol, {})
        pe = _num(f.get("trailing_pe"))
        s = social.get(symbol, {})

        results.append(AnalysisResult(
            symbol=symbol,
            as_of=str(row.get("history_through") or as_of),
            best_model=str(row.get("best_model", "unknown")),
            predicted_next_return=pred,
            expected_return=pred * PERIODS_PER_YEAR,
            rmse=rmse,
            mae=_num(row.get("mae")) or 0.0,
            confidence=abs(pred) / (abs(pred) + rmse) if (abs(pred) + rmse) > 0 else 0.0,
            daily_volatility=_num(row.get("daily_volatility")) or vol / PERIODS_PER_YEAR ** 0.5,
            annual_volatility=vol,
            max_drawdown=abs(drawdown),
            news_sentiment=sentiment,
            news_count=int(count),
            social_sentiment=_num(s.get("score")),
            social_source=s.get("source"),
            earnings_yield=1.0 / pe if pe and pe > 0 else None,
            dividend_yield=_num(f.get("dividend_yield")),
            savings_rate=savings_rate,
            last_stored_price=_num(row.get("last_stored_price")),
            price_time=str(row["price_time"]) if pd.notna(row.get("price_time")) else None,
            provisional_next_return=_num(row.get("provisional_next_return")),
            live_status=row.get("live_status"),
        ))

    return results


def run_and_adapt(savings_rate: float, history: pd.DataFrame | None = None,
                  db_path: Path = DATABASE_PATH) -> tuple[pd.DataFrame, list[AnalysisResult]]:
    """Call the existing run_analysis (needs the Data Agent's database), then adapt."""

    from wealth_investor.agents.analysis_agent import run_analysis

    analysis = run_analysis(history, db_path=db_path)
    return analysis, to_results(analysis, savings_rate, db_path)
