"""SQLite database for user data, kept apart from the market-data database.

Tables
  users          one row per account; passwords stored only as scrypt hashes
  user_goals     every goal a user submitted, with the settings read from it
  plan_runs      every plan the agents produced for a user, and when it was applied
  paper_accounts one practice portfolio per user (starting cash, start time)
  paper_trades   practice trades, per user
  paper_values   practice portfolio value history, per user
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from wealth_investor.common.config import USERS_DATABASE_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_login_at TEXT
);
CREATE TABLE IF NOT EXISTS user_goals (
    goal_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    goal TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    saved_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_user_goals_user ON user_goals (user_id, goal_id);
CREATE TABLE IF NOT EXISTS plan_runs (
    run_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    goal TEXT NOT NULL,
    profile_json TEXT NOT NULL,
    guard_status TEXT NOT NULL,
    actions_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    applied_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_plan_runs_user ON plan_runs (user_id, created_at);
CREATE TABLE IF NOT EXISTS paper_accounts (
    user_id INTEGER PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
    initial_cash REAL NOT NULL,
    started_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_trades (
    trade_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    batch_id TEXT NOT NULL,
    action TEXT NOT NULL,
    symbol TEXT NOT NULL,
    amount REAL NOT NULL,
    shares REAL,
    price REAL,
    price_at TEXT,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_trades_user_batch ON paper_trades (user_id, batch_id);
CREATE TABLE IF NOT EXISTS paper_values (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (user_id) ON DELETE CASCADE,
    recorded_at TEXT NOT NULL,
    value REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paper_values_user ON paper_values (user_id, id);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect(path: Path = USERS_DATABASE_PATH):
    """Open the user database, creating it and its tables when missing."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()
