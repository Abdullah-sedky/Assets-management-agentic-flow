"""New SQLite tables, added beside the Data Agent's tables in the same file.

The existing tables (assets, live_trades, market_bars, financial_news,
bank_savings_rates) are created by the existing Data Agent and not touched.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from wealth_investor.common.config import DATABASE_PATH

NEW_TABLES = """
CREATE TABLE IF NOT EXISTS fundamentals (
    symbol TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    quote_type TEXT,
    trailing_pe REAL,
    forward_pe REAL,
    dividend_yield REAL,
    raw_json TEXT,
    PRIMARY KEY (symbol, fetched_at)
);
CREATE TABLE IF NOT EXISTS social_sentiment (
    symbol TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    score REAL NOT NULL CHECK (score BETWEEN -1 AND 1),
    source TEXT NOT NULL,
    raw_json TEXT,
    PRIMARY KEY (symbol, fetched_at, source)
);
CREATE TABLE IF NOT EXISTS social_posts (
    id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    created_at TEXT,
    body TEXT,
    label TEXT
);
CREATE TABLE IF NOT EXISTS agent_heartbeats (
    agent TEXT NOT NULL,
    beat_at TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT
);
CREATE TABLE IF NOT EXISTS daily_history (
    date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    close REAL NOT NULL,
    adjusted_close REAL NOT NULL,
    daily_return REAL,
    PRIMARY KEY (symbol, date)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    profile_json TEXT,
    output_json TEXT,
    llm_log_json TEXT
);
CREATE TABLE IF NOT EXISTS paper_account (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    initial_cash REAL NOT NULL,
    started_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id INTEGER PRIMARY KEY,
    batch_id TEXT NOT NULL,
    action TEXT NOT NULL,
    symbol TEXT NOT NULL,
    amount REAL NOT NULL,
    shares REAL,
    price REAL,
    price_at TEXT,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_trades_batch ON paper_trades (batch_id);
CREATE TABLE IF NOT EXISTS paper_values (
    id INTEGER PRIMARY KEY,
    recorded_at TEXT NOT NULL,
    value REAL NOT NULL
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(path: Path = DATABASE_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(NEW_TABLES)
        yield conn
        conn.commit()
    finally:
        conn.close()


def table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                       (name,)).fetchone()
    return row is not None


def heartbeat(agent: str, status: str, detail: str = "", path: Path = DATABASE_PATH) -> None:
    with connect(path) as conn:
        conn.execute("INSERT INTO agent_heartbeats VALUES (?, ?, ?, ?)",
                     (agent, utc_now(), status, detail[:500]))


def latest_heartbeats(path: Path = DATABASE_PATH) -> dict[str, tuple[str, str]]:
    """agent -> (beat_at, status) of its newest heartbeat."""

    if not Path(path).is_file():
        return {}
    with connect(path) as conn:
        rows = conn.execute("""SELECT agent, MAX(beat_at), status FROM agent_heartbeats
                               GROUP BY agent""").fetchall()
    return {agent: (beat, status) for agent, beat, status in rows}


def save_history(history: pd.DataFrame, path: Path = DATABASE_PATH) -> None:
    cols = ["date", "symbol", "close", "adjusted_close", "daily_return"]
    rows = history[cols].astype(object).where(history[cols].notna(), None)
    with connect(path) as conn:
        conn.executemany("INSERT OR REPLACE INTO daily_history VALUES (?, ?, ?, ?, ?)",
                         rows.itertuples(index=False, name=None))


def load_history(path: Path = DATABASE_PATH) -> pd.DataFrame:
    if not Path(path).is_file():
        return pd.DataFrame()
    with connect(path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM daily_history ORDER BY symbol, date", conn)


def log_run(profile: dict, output: dict, llm_log: list, path: Path = DATABASE_PATH) -> None:
    with connect(path) as conn:
        conn.execute("INSERT INTO runs (started_at, profile_json, output_json, llm_log_json)"
                     " VALUES (?, ?, ?, ?)",
                     (utc_now(), json.dumps(profile, default=str),
                      json.dumps(output, default=str), json.dumps(llm_log, default=str)))
