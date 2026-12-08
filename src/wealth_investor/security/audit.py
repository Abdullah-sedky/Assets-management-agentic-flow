"""Tamper-evident audit log (layer 5): every row's hash covers the row before it.

Each entry stores the hash of the previous entry. Editing a row, deleting one
from the middle or from the start, or inserting one breaks the chain, and
verify() reports the first bad entry.

Set AUDIT_HMAC_KEY in .env before the first entry is written (and never change
it). With a key the hashes are HMAC-SHA256, so someone who can edit the SQLite
file but does not know the key cannot recompute the chain after changing a row.
Without a key they are plain SHA-256: that still catches accidental edits and
careless tampering, but not a deliberate attacker who rewrites every later hash.

Not covered: deleting the newest entries (truncation) leaves a valid shorter
chain. Copy head() somewhere outside the database now and then (a commit, the
report) to detect that.

What is logged: who did what and when (sign-ins, plan runs and their guard
result, applied plans, stop-loss halts, resumes, rate limits). Never passwords,
goal text or prompts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from wealth_investor.common.config import USERS_DATABASE_PATH, load_env
from wealth_investor.users import store as users_store

load_env()  # AUDIT_HMAC_KEY must be in the environment before the first hash is computed,
# otherwise early entries are plain SHA-256 and later ones HMAC, and verify() would cry tampering

GENESIS = "0" * 64
MAX_DETAIL_CHARS = 2000

TABLE = """
CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    user_id INTEGER,
    event TEXT NOT NULL,
    detail TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    row_hash TEXT NOT NULL
)
"""


def _digest(prev: str, at: str, user_id: int | None, event: str, detail: str) -> str:
    payload = json.dumps([prev, at, user_id, event, detail], separators=(",", ":"),
                         ensure_ascii=False).encode("utf-8")
    key = os.environ.get("AUDIT_HMAC_KEY", "").encode("utf-8")
    return hmac.new(key, payload, "sha256").hexdigest() if key else hashlib.sha256(payload).hexdigest()


def append(db: sqlite3.Connection, user_id: int | None, event: str,
           detail: dict | None = None, now: str | None = None) -> str:
    """Add one entry inside the caller's transaction and return its hash.

    Call it after BEGIN IMMEDIATE (or use log()) so two writers cannot both extend
    the same previous entry.
    """

    db.execute(TABLE)
    text = json.dumps(detail or {}, sort_keys=True, ensure_ascii=False, default=str)[:MAX_DETAIL_CHARS]
    row = db.execute("SELECT row_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    prev = row[0] if row else GENESIS
    at = now or datetime.now(timezone.utc).isoformat()
    digest = _digest(prev, at, user_id, event, text)
    db.execute("INSERT INTO audit_log (at, user_id, event, detail, prev_hash, row_hash) "
               "VALUES (?, ?, ?, ?, ?, ?)", (at, user_id, event, text, prev, digest))
    return digest


def verify(db: sqlite3.Connection) -> tuple[bool, int, int | None]:
    """(chain is intact, entries checked, seq of the first bad entry)."""

    db.execute(TABLE)
    prev, checked = GENESIS, 0
    for seq, at, user_id, event, detail, prev_hash, row_hash in db.execute(
            "SELECT seq, at, user_id, event, detail, prev_hash, row_hash FROM audit_log ORDER BY seq"):
        expected = _digest(prev_hash, at, user_id, event, detail)
        if prev_hash != prev or not hmac.compare_digest(row_hash, expected):
            return False, checked, seq
        prev, checked = row_hash, checked + 1
    return True, checked, None


def head(db: sqlite3.Connection) -> str:
    """Hash of the newest entry: store a copy outside the database to detect truncation."""

    db.execute(TABLE)
    row = db.execute("SELECT row_hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    return row[0] if row else GENESIS


# ---------------------------------------------------------------- convenience (own connection)

def log(user_id: int | None, event: str, detail: dict | None = None,
        db_path: Path = USERS_DATABASE_PATH) -> None:
    with users_store.connect(db_path) as db:
        db.execute("BEGIN IMMEDIATE")
        append(db, user_id, event, detail)


def verify_chain(db_path: Path = USERS_DATABASE_PATH) -> tuple[bool, int, int | None]:
    with users_store.connect(db_path) as db:
        return verify(db)


def recent_events(user_id: int, limit: int = 10, db_path: Path = USERS_DATABASE_PATH) -> list[dict]:
    with users_store.connect(db_path) as db:
        db.execute(TABLE)
        rows = db.execute("SELECT at, event, detail FROM audit_log WHERE user_id = ? "
                          "ORDER BY seq DESC LIMIT ?", (user_id, limit)).fetchall()
    return [{"at": at[:19].replace("T", " "), "event": event, "detail": detail}
            for at, event, detail in rows]


if __name__ == "__main__":  # python -m wealth_investor.security.audit
    ok, checked, bad = verify_chain()
    print(f"{'INTACT' if ok else f'TAMPERED at entry #{bad}'}: {checked} entries verified")
    with users_store.connect(USERS_DATABASE_PATH) as _db:
        print("head:", head(_db))