"""User accounts, saved goals and plan history in the user database."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wealth_investor.agents.decision_agent import UserProfile
from wealth_investor.common.config import DATABASE_PATH, USERS_DATABASE_PATH
from wealth_investor.users.store import connect, utc_now

USERNAME_RULE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD_LENGTH = 8
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2 ** 14, 8, 1, 32


@dataclass(frozen=True)
class User:
    user_id: int
    username: str


# ------------------------------------------------------------------ passwords

def hash_password(password: str) -> str:
    """Salted scrypt hash, stored as scrypt$n$r$p$salt$hash (hex)."""

    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R,
                            p=SCRYPT_P, dklen=SCRYPT_LEN)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = stored.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n),
                                r=int(r), p=int(p), dklen=len(bytes.fromhex(expected)))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), expected)


# A hash to check against when the username does not exist, so a wrong
# username takes as long as a wrong password.
_DUMMY_HASH = hash_password("not-a-real-password")


# ------------------------------------------------------------------ accounts

def create_user(username: str, password: str, path: Path = USERS_DATABASE_PATH,
                legacy_path: Path | None = DATABASE_PATH) -> User:
    """Create an account. The very first account inherits the old practice portfolio."""

    username = username.strip()
    if not USERNAME_RULE.match(username):
        raise ValueError("Use 3 to 32 letters, digits, dots, dashes or underscores for the username.")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Use a password of at least {MIN_PASSWORD_LENGTH} characters.")

    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        first = db.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        try:
            cursor = db.execute(
                "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                (username, hash_password(password), utc_now()))
        except sqlite3.IntegrityError:
            raise ValueError("That username is taken. Choose another one.") from None
        user = User(cursor.lastrowid, username)
        if first and legacy_path is not None:
            _adopt_legacy_portfolio(db, user.user_id, Path(legacy_path))
    return user


def authenticate(username: str, password: str, path: Path = USERS_DATABASE_PATH) -> User | None:
    with connect(path) as db:
        row = db.execute("SELECT user_id, username, password_hash FROM users WHERE username = ?",
                         (username.strip(),)).fetchone()
        if row is None:
            verify_password(password, _DUMMY_HASH)
            return None
        if not verify_password(password, row[2]):
            return None
        db.execute("UPDATE users SET last_login_at = ? WHERE user_id = ?", (utc_now(), row[0]))
    return User(row[0], row[1])


def _adopt_legacy_portfolio(db: sqlite3.Connection, user_id: int, legacy_path: Path) -> bool:
    """Copy the single-user practice portfolio from the market database, read-only."""

    if not legacy_path.is_file():
        return False
    try:
        old = sqlite3.connect(f"file:{legacy_path.as_posix()}?mode=ro", uri=True, timeout=10)
    except sqlite3.Error:
        return False
    try:
        tables = {r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"paper_account", "paper_trades", "paper_values"} <= tables:
            return False
        account = old.execute("SELECT initial_cash, started_at FROM paper_account WHERE id = 1").fetchone()
        if account is None:
            return False
        db.execute("INSERT INTO paper_accounts (user_id, initial_cash, started_at) VALUES (?, ?, ?)",
                   (user_id, *account))
        for trade in old.execute("""
            SELECT batch_id, action, symbol, amount, shares, price, price_at, recorded_at
            FROM paper_trades ORDER BY trade_id"""):
            db.execute("""
                INSERT INTO paper_trades (user_id, batch_id, action, symbol, amount, shares,
                                          price, price_at, recorded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""", (user_id, *trade))
        for recorded_at, value in old.execute("SELECT recorded_at, value FROM paper_values ORDER BY id"):
            db.execute("INSERT INTO paper_values (user_id, recorded_at, value) VALUES (?, ?, ?)",
                       (user_id, recorded_at, value))
        return True
    finally:
        old.close()


def account_summary(user_id: int, path: Path = USERS_DATABASE_PATH) -> dict:
    """Dates and activity counts for the profile page."""

    with connect(path) as db:
        created, last_login = db.execute(
            "SELECT created_at, last_login_at FROM users WHERE user_id = ?", (user_id,)).fetchone()
        goals = db.execute("SELECT COUNT(*) FROM user_goals WHERE user_id = ?", (user_id,)).fetchone()[0]
        plans, applied = db.execute(
            "SELECT COUNT(*), COUNT(applied_at) FROM plan_runs WHERE user_id = ?", (user_id,)).fetchone()
    return {"created_at": created, "last_login_at": last_login,
            "goals": goals, "plans": plans, "applied": applied}


# ------------------------------------------------------------------ goals

def save_goal(user_id: int, goal: str, profile: UserProfile,
              path: Path = USERS_DATABASE_PATH) -> None:
    with connect(path) as db:
        db.execute("INSERT INTO user_goals (user_id, goal, profile_json, saved_at) VALUES (?, ?, ?, ?)",
                   (user_id, goal, profile.model_dump_json(), utc_now()))


def latest_goal(user_id: int, path: Path = USERS_DATABASE_PATH) -> tuple[str, UserProfile] | None:
    with connect(path) as db:
        row = db.execute("""SELECT goal, profile_json FROM user_goals WHERE user_id = ?
                            ORDER BY goal_id DESC LIMIT 1""", (user_id,)).fetchone()
    if row is None:
        return None
    return row[0], UserProfile.model_validate_json(row[1])


# ------------------------------------------------------------------ plan history

def record_plan(user_id: int, run_id: str, goal: str, profile: UserProfile, output,
                path: Path = USERS_DATABASE_PATH) -> None:
    """Store one agent run: the settings used, the Safety Guard verdict and the trades."""

    actions = [{"action": a.action.value, "symbol": a.symbol, "amount": a.amount}
               for a in output.approved_actions]
    with connect(path) as db:
        db.execute("""
            INSERT OR REPLACE INTO plan_runs (run_id, user_id, created_at, goal, profile_json,
                                              guard_status, actions_json, explanation)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, user_id, utc_now(), goal, profile.model_dump_json(),
             str(output.guard_status), json.dumps(actions), output.explanation or ""))


def mark_applied(user_id: int, run_id: str, path: Path = USERS_DATABASE_PATH) -> None:
    with connect(path) as db:
        db.execute("UPDATE plan_runs SET applied_at = ? WHERE user_id = ? AND run_id = ?",
                   (utc_now(), user_id, run_id))


def plan_history(user_id: int, limit: int = 20, path: Path = USERS_DATABASE_PATH) -> pd.DataFrame:
    with connect(path) as db:
        rows = db.execute("""
            SELECT created_at, goal, guard_status, actions_json, applied_at FROM plan_runs
            WHERE user_id = ? ORDER BY created_at DESC LIMIT ?""", (user_id, limit)).fetchall()
    return pd.DataFrame([{
        "created_at": created, "goal": goal, "safety_check": status.lower(),
        "trades": len(json.loads(actions)), "applied": applied is not None,
    } for created, goal, status, actions, applied in rows])
