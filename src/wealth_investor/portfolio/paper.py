"""Persistent practice trades and portfolio valuation from saved market prices.

Each user has their own practice portfolio in the user database
(USERS_DATABASE_PATH); prices are read from the market database (DATABASE_PATH).
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from typing import Literal

import pandas as pd

from wealth_investor.agents.analysis_agent.data_sources import load_database_updates
from wealth_investor.agents.analysis_agent.live_forecasting import LIVE_MAX_AGE_MINUTES
from wealth_investor.agents.decision_agent import (
    SAVINGS, ActionType, DecisionPlan, PortfolioState, ProposedAction, UserProfile,
    load_asset_types,
)
from wealth_investor.agents.safety_guard.safety_guard import GuardStatus, review_plan
from wealth_investor.common.config import DATABASE_PATH, USERS_DATABASE_PATH
from wealth_investor.data_agents.store import connect as connect_market
from wealth_investor.users.store import connect


@dataclass(frozen=True)
class Quote:
    price: float
    at: pd.Timestamp
    source: Literal["Intraday", "Daily close", "Last trade"]

    def label(self, now: pd.Timestamp) -> str:
        if self.source == "Intraday":
            return ("Live" if now - self.at <= pd.Timedelta(minutes=LIVE_MAX_AGE_MINUTES)
                    else "Stale intraday")
        if self.source == "Daily close" and now - self.at > pd.Timedelta(days=4):
            return "Older daily close"
        return self.source


@dataclass
class Holding:
    shares: float = 0.0
    basis: float = 0.0
    last_fill: Quote | None = None


@dataclass
class Account:
    initial_cash: float
    cash: float
    savings: float = 0.0
    realized: float = 0.0
    holdings: dict[str, Holding] = field(default_factory=dict)
    trades: list[dict] = field(default_factory=list)

    @property
    def revision(self) -> int:
        return len(self.trades)

    def record(self, trade: dict) -> None:
        symbol, action, amount = trade["symbol"], trade["action"], trade["amount"]
        if symbol == SAVINGS:
            transfer = amount if action == ActionType.MOVE_TO_SAVINGS else -amount
            self.savings += transfer
            self.cash -= transfer
        else:
            holding = self.holdings.setdefault(symbol, Holding())
            shares = trade["shares"]
            holding.last_fill = Quote(trade["price"], pd.Timestamp(trade["price_at"]), "Last trade")
            if action == ActionType.BUY:
                holding.shares += shares
                holding.basis += amount
                self.cash -= amount
            else:
                cost = holding.basis * min(shares / holding.shares, 1.0)
                self.realized += amount - cost
                holding.shares -= shares
                holding.basis -= cost
                self.cash += amount
                if holding.shares <= 1e-10:
                    del self.holdings[symbol]
        self.trades.append(trade)

    def mark(self, symbol: str, quotes: dict[str, Quote]) -> Quote:
        fill = self.holdings[symbol].last_fill
        quote = quotes.get(symbol)
        return quote if quote is not None and quote.at >= fill.at else fill

    def portfolio(self, quotes: dict[str, Quote], *, halted: bool = False) -> PortfolioState:
        return PortfolioState(
            cash=max(0.0, round(self.cash, 2)), savings=max(0.0, round(self.savings, 2)),
            holdings={s: h.shares * self.mark(s, quotes).price for s, h in self.holdings.items()},
            trading_halted=halted,
        )


def saved_quotes(path: Path = DATABASE_PATH) -> dict[str, Quote]:
    live, _ = load_database_updates(path)
    quotes = {}
    now = pd.Timestamp.now(tz="UTC")

    def add(symbol, price, at, source):
        stamp = pd.to_datetime(at, utc=True, errors="coerce")
        if (pd.notna(stamp) and stamp <= now and isfinite(price) and price > 0
                and (symbol not in quotes or stamp > quotes[symbol].at)):
            quotes[symbol] = Quote(float(price), stamp, source)

    if path.is_file():
        with connect_market(path) as db:
            prices = db.execute("""
                SELECT h.symbol, h.close, h.date FROM daily_history h
                JOIN (SELECT symbol, MAX(date) AS date FROM daily_history GROUP BY symbol) l
                USING (symbol, date)
            """).fetchall()
        for symbol, close, date in prices:
            at = (pd.Timestamp(date) + pd.Timedelta(hours=16)).tz_localize("America/New_York")
            add(symbol, close, at, "Daily close")
    for row in live.itertuples():
        add(row.symbol, row.last_stored_price, row.price_time, "Intraday")
    return quotes


def start(user_id: int, initial_cash: float, path: Path = USERS_DATABASE_PATH) -> None:
    if not isfinite(initial_cash) or initial_cash < 1:
        raise ValueError("Enter at least $1 in starting cash.")
    with connect(path) as db:
        db.execute("INSERT OR IGNORE INTO paper_accounts (user_id, initial_cash, started_at) "
                   "VALUES (?, ?, ?)", (user_id, round(initial_cash, 2), _now()))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _account(db, user_id: int) -> Account | None:
    row = db.execute("SELECT initial_cash FROM paper_accounts WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        return None
    account = Account(row[0], row[0])
    rows = db.execute("""
        SELECT action, symbol, amount, shares, price, price_at, recorded_at
        FROM paper_trades WHERE user_id = ? ORDER BY trade_id
    """, (user_id,))
    for trade in rows:
        account.record(dict(zip((col[0] for col in rows.description), trade)))
    return account


def read_account(user_id: int, path: Path = USERS_DATABASE_PATH) -> Account | None:
    if not Path(path).is_file():
        return None
    with connect(path) as db:
        return _account(db, user_id)


def _peak(db, user_id: int, account: Account, value: float) -> float:
    return max(account.initial_cash, value,
               db.execute("SELECT COALESCE(MAX(value), 0) FROM paper_values WHERE user_id = ?",
                          (user_id,)).fetchone()[0])


def observe(user_id: int, account: Account, quotes: dict[str, Quote],
            path: Path = USERS_DATABASE_PATH):
    """Sample changes in value and return the persisted chart and observed peak."""
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        revision = db.execute("SELECT COUNT(*) FROM paper_trades WHERE user_id = ?",
                              (user_id,)).fetchone()[0]
        if revision == account.revision:
            _record_value(db, user_id, account.portfolio(quotes).total_value())
        values = pd.read_sql_query("SELECT recorded_at, value FROM paper_values WHERE user_id = ? "
                                   "ORDER BY id", db, params=(user_id,))
        started_at = db.execute("SELECT started_at FROM paper_accounts WHERE user_id = ?",
                                (user_id,)).fetchone()[0]
    baseline = pd.DataFrame({"recorded_at": [started_at], "value": [account.initial_cash]})
    history = pd.concat([baseline, values], ignore_index=True)
    return history, float(history["value"].max())


def _record_value(db, user_id: int, value: float) -> None:
    previous = db.execute("SELECT value FROM paper_values WHERE user_id = ? ORDER BY id DESC LIMIT 1",
                          (user_id,)).fetchone()
    if previous is None or round(value, 2) != previous[0]:
        db.execute("INSERT INTO paper_values (user_id, recorded_at, value) VALUES (?, ?, ?)",
                   (user_id, _now(), round(value, 2)))


def apply_plan(
    user_id: int, batch: str, revision: int, plan: DecisionPlan, actions: list[ProposedAction],
    profile: UserProfile, quotes: dict[str, Quote], *, halted: bool = False,
    peak: float | None = None, path: Path = USERS_DATABASE_PATH,
) -> bool:
    """Replay an approved recommendation once, with a fresh safety check."""
    with connect(path) as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM paper_trades WHERE user_id = ? AND batch_id = ?",
                      (user_id, batch)).fetchone():
            return False
        account = _account(db, user_id)
        if account is None or account.revision != revision:
            raise ValueError("The practice portfolio changed. Run the agents again.")
        portfolio = account.portfolio(quotes, halted=halted)
        report = review_plan(plan.model_copy(update={"actions": actions}), profile, portfolio,
                             load_asset_types(),
                             max(peak, portfolio.total_value()) if peak is not None
                             else _peak(db, user_id, account, portfolio.total_value()))
        if report.status != GuardStatus.APPROVED or report.trading_halted:
            raise ValueError(report.message)

        for action in report.approved_actions:
            symbol = action.symbol
            amount = action.amount
            quote = None if symbol == SAVINGS else quotes.get(symbol)
            if symbol != SAVINGS and (quote is None or (
                symbol in account.holdings and quote.at < account.mark(symbol, quotes).at
            )):
                raise ValueError(f"No usable saved price for {symbol}. Refresh market data and rerun the agents.")
            trade = {
                "action": action.action.value, "symbol": symbol, "amount": amount,
                "shares": amount / quote.price if quote else None,
                "price": quote.price if quote else None,
                "price_at": quote.at.isoformat() if quote else None,
                "recorded_at": _now(),
            }
            account.record(trade)
            db.execute("""
                INSERT INTO paper_trades
                    (user_id, batch_id, action, symbol, amount, shares, price, price_at, recorded_at)
                VALUES (:user_id, :batch_id, :action, :symbol, :amount, :shares, :price, :price_at,
                        :recorded_at)
            """, {**trade, "user_id": user_id, "batch_id": batch})
        _record_value(db, user_id, account.portfolio(quotes).total_value())
        return True