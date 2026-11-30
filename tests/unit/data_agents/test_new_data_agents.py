"""Fundamental and social agents, store and adapter, all offline (mocked HTTP)."""

import sqlite3

import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent.result_adapter import to_results
from wealth_investor.data_agents import fundamental_agent, social_sentiment, store

# Shapes seen from yfinance 0.2.66 (Nov 2026)
INFO = {
    "SPY": {"quoteType": "ETF", "trailingPE": 23.17, "dividendYield": 1.0, "yield": 0.01},
    "AAPL": {"quoteType": "EQUITY", "trailingPE": 39.6, "forwardPE": 33.9,
             "dividendYield": 0.3, "trailingAnnualDividendYield": 0.00298},
    "GLD": {"quoteType": "ETF", "trailingPE": None, "dividendYield": 0.0, "yield": 0.0},
}


@pytest.mark.parametrize("symbol,pe,dividend", [
    ("SPY", 23.17, 0.01),     # ETF: fraction from `yield`
    ("AAPL", 39.6, 0.003),    # stock: dividendYield is a percent -> /100
    ("GLD", None, None),      # gold: no P/E, no dividend -> no data
])
def test_parse_info_normalises_yields_to_fractions(symbol, pe, dividend):
    row = fundamental_agent.parse_info(symbol, INFO[symbol])
    assert row["trailing_pe"] == pe
    assert row["dividend_yield"] == (pytest.approx(dividend) if dividend else None)


def test_one_failing_symbol_does_not_stop_the_others(tmp_path):
    db = tmp_path / "t.sqlite3"

    def fetch(symbol):
        if symbol == "QQQ":
            raise ConnectionError("429")
        return INFO.get(symbol, INFO["SPY"])

    errors = fundamental_agent.collect_once(["SPY", "QQQ", "GLD"], fetch, db)

    assert list(errors) == ["QQQ"]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM fundamentals").fetchone()[0] == 2
    assert store.latest_heartbeats(db)["fundamental"][1] == "ok"


SENTISENSE = [{"timestamp": 1, "value": 0.2}, {"timestamp": 2, "value": 0.35},
              {"timestamp": 3}]  # last point has no reading
STOCKTWITS = {"messages": [
    {"id": 1, "body": "up", "entities": {"sentiment": {"basic": "Bullish"}}},
    {"id": 2, "body": "up", "entities": {"sentiment": {"basic": "Bullish"}}},
    {"id": 3, "body": "down", "entities": {"sentiment": {"basic": "Bearish"}}},
    {"id": 4, "body": "meh", "entities": {"sentiment": None}},
]}


def test_parsers():
    assert social_sentiment.parse_sentisense(SENTISENSE) == 0.35
    assert social_sentiment.parse_sentisense([]) is None
    score, posts = social_sentiment.parse_stocktwits(STOCKTWITS)
    assert score == pytest.approx(1 / 3) and len(posts) == 4


def test_sentisense_is_used_when_a_key_is_set(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTISENSE_API_KEY", "test-key")
    sources = social_sentiment.collect_once(["AAPL"], lambda url, h: SENTISENSE,
                                            tmp_path / "t.sqlite3")
    assert sources == {"AAPL": "sentisense"}


def test_falls_back_to_stocktwits_when_sentisense_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTISENSE_API_KEY", "test-key")

    def get(url, headers):
        if "sentisense" in url:
            raise ConnectionError("down")
        return STOCKTWITS

    db = tmp_path / "t.sqlite3"
    assert social_sentiment.collect_once(["SPY"], get, db) == {"SPY": "stocktwits"}
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM social_posts").fetchone()[0] == 4


def test_both_sources_failing_degrades_cleanly(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTISENSE_API_KEY", raising=False)
    monkeypatch.setattr(social_sentiment, "load_env", lambda: None)

    def down(url, headers):
        raise ConnectionError("offline")

    db = tmp_path / "t.sqlite3"
    sources = social_sentiment.collect_once(["SPY"], down, db)
    assert "stocktwits failed" in sources["SPY"]
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM social_sentiment").fetchone()[0] == 0
    assert store.latest_heartbeats(db)["social"][1] == "error"


def test_adapter_handles_missing_fundamentals_and_social(tmp_path):
    db = tmp_path / "t.sqlite3"
    with store.connect(db) as conn:
        conn.execute("INSERT INTO fundamentals VALUES ('SPY','2026-11-28','ETF',25,NULL,0.012,NULL)")
        conn.execute("INSERT INTO social_sentiment VALUES ('SPY','2026-11-28',0.3,'stocktwits',NULL)")
    table = pd.DataFrame([
        {"symbol": s, "best_model": "Random Forest", "predicted_next_return": 0.0004,
         "mae": 0.008, "rmse": 0.01, "daily_volatility": 0.01, "annual_volatility": 0.16,
         "maximum_drawdown": 0.2} for s in ("SPY", "GLD")])

    spy, gld = to_results(table, 0.0176, db)

    assert spy.earnings_yield == pytest.approx(0.04) and spy.dividend_yield == 0.012
    assert spy.social_sentiment == 0.3 and spy.social_source == "stocktwits"
    assert spy.expected_return == pytest.approx(0.0004 * 252)
    assert spy.confidence == pytest.approx(0.0004 / 0.0104)
    assert gld.earnings_yield is None and gld.dividend_yield is None
    assert gld.social_sentiment is None and gld.news_count == 0


def test_history_cache_round_trip(tmp_path):
    db = tmp_path / "t.sqlite3"
    history = pd.DataFrame({"date": ["2026-11-26", "2026-11-27"], "symbol": ["SPY", "SPY"],
                            "close": [1.0, 1.1], "adjusted_close": [1.0, 1.1],
                            "daily_return": [None, 0.1]})
    store.save_history(history, db)
    loaded = store.load_history(db)
    assert len(loaded) == 2 and loaded["daily_return"].iloc[1] == pytest.approx(0.1)
