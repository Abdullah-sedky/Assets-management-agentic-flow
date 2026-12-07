"""Live stop-loss monitor for every user's practice portfolio.

The monitor is the ONLY writer of the guard_state table (one row per user, in
the users database). On a timer it values each practice portfolio with the
newest saved prices (intraday bars when the Data Agent has them, else the last
daily close), keeps the high-water mark, and sets a halt flag that stays set
until the user calls resume_trading(). The rest of the system only reads that
flag with is_halted(user_id) and passes it as PortfolioState.trading_halted,
so the Safety Guard's rule 1 (STOP_LOSS_HALT) blocks every trade at once.
safety_guard.py itself is not changed.

Failure rule: if a portfolio cannot be valued (no account, no saved goal,
bad trade row, database error) that user's tick is skipped and an "error"
heartbeat is written. The monitor never halts on a guess, never lifts a halt
on one, and one bad user or tick never stops the loop.

Limits: deposits and withdrawals look like gains and losses to this code. A
withdrawal can trip the stop-loss; a deposit raises the peak. Call
resume_trading() after one. A holding with no saved quote is valued at its
last fill price (same rule as the app's portfolio page).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from wealth_investor.agents.decision_agent import PortfolioState, UserProfile
from wealth_investor.common.config import DATABASE_PATH, USERS_DATABASE_PATH
from wealth_investor.data_agents import store as market_store
from wealth_investor.portfolio import paper
from wealth_investor.users import store as users_store
from wealth_investor.users.accounts import latest_goal

AGENT = "safety_guard"

GUARD_TABLE = """
CREATE TABLE IF NOT EXISTS guard_state (
    user_id INTEGER PRIMARY KEY REFERENCES users (user_id) ON DELETE CASCADE,
    peak_value REAL NOT NULL,
    last_value REAL NOT NULL,
    halted INTEGER NOT NULL DEFAULT 0,
    halted_at TEXT,
    checked_at TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class HaltState:
    peak_value: float
    halted: bool = False
    halted_at: str | None = None


def evaluate(value: float, stop_loss: float, state: HaltState | None, now: str,
             start_peak: float = 0.0) -> HaltState:
    """Pure rule: raise the peak, halt on a big enough fall, never un-halt.

    Same test as safety_guard.stop_loss_triggered: (peak - value) / peak >= stop_loss.
    start_peak seeds the first peak (the account's starting cash), so a loss
    that happened before the monitor started still counts.
    """

    if state is None:
        state = HaltState(peak_value=max(start_peak, value))
    peak = max(state.peak_value, value)
    if state.halted:
        return HaltState(peak, True, state.halted_at)
    if peak > 0 and (peak - value) / peak >= stop_loss:
        return HaltState(peak, True, now)
    return HaltState(peak)


# ---------------------------------------------------------------- guard_state

def _load(db, user_id: int) -> HaltState | None:
    db.executescript(GUARD_TABLE)
    row = db.execute("SELECT peak_value, halted, halted_at FROM guard_state WHERE user_id = ?",
                     (user_id,)).fetchone()
    return None if row is None else HaltState(row[0], bool(row[1]), row[2])


def _save(db, user_id: int, state: HaltState, value: float) -> None:
    db.execute(
        """INSERT INTO guard_state (user_id, peak_value, last_value, halted, halted_at, checked_at)
           VALUES (?, ?, ?, ?, ?, ?)
           ON CONFLICT (user_id) DO UPDATE SET peak_value = excluded.peak_value,
               last_value = excluded.last_value, halted = excluded.halted,
               halted_at = excluded.halted_at, checked_at = excluded.checked_at""",
        (user_id, state.peak_value, value, int(state.halted), state.halted_at,
         market_store.utc_now()))


def guard_state(user_id: int, users_db: Path = USERS_DATABASE_PATH) -> HaltState | None:
    if not Path(users_db).is_file():
        return None
    with users_store.connect(users_db) as db:
        return _load(db, user_id)


def is_halted(user_id: int, users_db: Path = USERS_DATABASE_PATH) -> bool:
    """Read-only check for the pipeline and the app. Pass the result as trading_halted."""

    state = guard_state(user_id, users_db)
    return bool(state and state.halted)


def resume_trading(user_id: int, users_db: Path = USERS_DATABASE_PATH,
                   market_db: Path = DATABASE_PATH) -> None:
    """User action. Clears the halt and restarts the peak at the current value.

    Without the peak reset the next tick would halt again at once.
    """

    value = live_portfolio(user_id, users_db, market_db).total_value()
    with users_store.connect(users_db) as db:
        db.execute("BEGIN IMMEDIATE")
        if _load(db, user_id) is not None:
            _save(db, user_id, HaltState(value), value)


# ---------------------------------------------------------------- valuation

def live_portfolio(user_id: int, users_db: Path = USERS_DATABASE_PATH,
                   market_db: Path = DATABASE_PATH) -> PortfolioState:
    """The user's practice portfolio marked to the newest saved prices.

    Uses the same Account and Quote code as the app, so the monitor and the
    portfolio page always agree on the value.
    """

    account = paper.read_account(user_id, users_db)
    if account is None:
        raise LookupError(f"user {user_id} has no practice portfolio")
    return account.portfolio(paper.saved_quotes(market_db))


def _user_ids(users_db: Path) -> list[int]:
    if not Path(users_db).is_file():
        return []
    with users_store.connect(users_db) as db:
        return [row[0] for row in db.execute("SELECT user_id FROM paper_accounts ORDER BY user_id")]


# ---------------------------------------------------------------- the loop

def check_user(user_id: int, users_db: Path = USERS_DATABASE_PATH,
               market_db: Path = DATABASE_PATH,
               profile: UserProfile | None = None) -> HaltState | None:
    """Value one portfolio once and save the result. None when it could not be valued."""

    try:
        if profile is None:
            saved = latest_goal(user_id, users_db)
            if saved is None:
                raise LookupError(f"user {user_id} has no saved goal, so no stop-loss")
            profile = saved[1]
        account = paper.read_account(user_id, users_db)
        if account is None:
            raise LookupError(f"user {user_id} has no practice portfolio")
        value = account.portfolio(paper.saved_quotes(market_db)).total_value()

        with users_store.connect(users_db) as db:
            db.execute("BEGIN IMMEDIATE")  # read and write the row in one step
            new = evaluate(value, profile.stop_loss, _load(db, user_id),
                           market_store.utc_now(), start_peak=account.initial_cash)
            _save(db, user_id, new, value)
    except Exception as error:
        market_store.heartbeat(AGENT, "error", f"user={user_id} {type(error).__name__}: {error}",
                               market_db)
        return None

    market_store.heartbeat(AGENT, "ok", f"user={user_id} value={value:.2f} "
                                        f"peak={new.peak_value:.2f} halted={new.halted}", market_db)
    return new


def check_all(users_db: Path = USERS_DATABASE_PATH,
              market_db: Path = DATABASE_PATH) -> dict[int, HaltState | None]:
    try:
        ids = _user_ids(users_db)
    except Exception as error:
        market_store.heartbeat(AGENT, "error", f"cannot list users: {error}", market_db)
        return {}
    return {user_id: check_user(user_id, users_db, market_db) for user_id in ids}


def run_forever(interval: float = 60.0, users_db: Path = USERS_DATABASE_PATH,
                market_db: Path = DATABASE_PATH,
                on_halt: Callable[[int, HaltState], None] | None = None,
                stop: threading.Event | None = None) -> None:
    """Check every user every `interval` seconds until `stop` is set.

    Run it in its own process (python -m wealth_investor.agents.safety_guard.Monitor)
    or a daemon thread. on_halt fires once per user, when the halt first appears.
    """

    stop = stop or threading.Event()
    try:  # halts already stored before start-up are not announced again
        was_halted = {uid: is_halted(uid, users_db) for uid in _user_ids(users_db)}
    except Exception:
        was_halted = {}
    while not stop.is_set():
        for user_id, state in check_all(users_db, market_db).items():
            if state is None:
                continue
            if state.halted and not was_halted.get(user_id, False) and on_halt is not None:
                try:
                    on_halt(user_id, state)
                except Exception as error:
                    market_store.heartbeat(AGENT, "error", f"on_halt failed: {error}", market_db)
            was_halted[user_id] = state.halted
        stop.wait(interval)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Live stop-loss monitor")
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between checks")
    args = parser.parse_args()
    run_forever(args.interval,
                on_halt=lambda uid, s: print(f"HALT user={uid} peak={s.peak_value:.2f} at {s.halted_at}"))
