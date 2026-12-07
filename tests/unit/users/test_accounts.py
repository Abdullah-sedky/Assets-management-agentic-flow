import sqlite3
from types import SimpleNamespace

import pytest

from wealth_investor.agents.decision_agent import ActionType, ProposedAction, UserProfile
from wealth_investor.portfolio import paper
from wealth_investor.users import (
    account_summary, authenticate, create_user, latest_goal, mark_applied, plan_history, record_plan, save_goal,
)
from wealth_investor.users.store import connect


def test_accounts_store_only_password_hashes(tmp_path):
    path = tmp_path / "users.sqlite3"
    user = create_user("Abdelrahman", "correct-horse", path, legacy_path=None)

    assert authenticate("abdelrahman", "correct-horse", path) == user  # username ignores case
    assert authenticate("Abdelrahman", "wrong-password", path) is None
    assert authenticate("nobody", "correct-horse", path) is None
    with connect(path) as db:
        stored = db.execute("SELECT password_hash FROM users").fetchone()[0]
    assert stored.startswith("scrypt$") and "correct-horse" not in stored


def test_usernames_are_unique_and_rules_are_checked(tmp_path):
    path = tmp_path / "users.sqlite3"
    create_user("trader", "long-enough", path, legacy_path=None)
    with pytest.raises(ValueError, match="taken"):
        create_user("TRADER", "long-enough", path, legacy_path=None)
    with pytest.raises(ValueError, match="password"):
        create_user("other", "short", path, legacy_path=None)
    with pytest.raises(ValueError, match="username"):
        create_user("a b", "long-enough", path, legacy_path=None)


def test_goals_and_plan_history_are_per_user(tmp_path):
    path = tmp_path / "users.sqlite3"
    alice = create_user("alice", "alice-password", path, legacy_path=None).user_id
    bob = create_user("bob", "bob-password!", path, legacy_path=None).user_id
    profile = UserProfile(balance=90_000, max_per_transaction=10_000, max_asset_share=0.2,
                          stop_loss=0.09, allowed_categories=["stocks", "savings"])

    save_goal(alice, "first goal", profile, path)
    save_goal(alice, "newer goal", profile, path)
    goal, saved = latest_goal(alice, path)
    assert goal == "newer goal" and saved == profile
    assert latest_goal(bob, path) is None

    output = SimpleNamespace(
        guard_status="APPROVED", explanation="Plan.",
        approved_actions=[ProposedAction(action=ActionType.MOVE_TO_SAVINGS, symbol="SAVINGS",
                                         amount=18_000, reason="Test")])
    record_plan(alice, "run-1", "newer goal", profile, output, path)
    mark_applied(alice, "run-1", path)
    history = plan_history(alice, path=path)
    assert history.loc[0, "trades"] == 1 and bool(history.loc[0, "applied"])
    assert plan_history(bob, path=path).empty
    summary = account_summary(alice, path)
    assert (summary["goals"], summary["plans"], summary["applied"]) == (2, 1, 1)
    assert account_summary(bob, path)["plans"] == 0


def _legacy_market_db(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE paper_account (id INTEGER PRIMARY KEY, initial_cash REAL, started_at TEXT);
        CREATE TABLE paper_trades (trade_id INTEGER PRIMARY KEY, batch_id TEXT, action TEXT,
            symbol TEXT, amount REAL, shares REAL, price REAL, price_at TEXT, recorded_at TEXT);
        CREATE TABLE paper_values (id INTEGER PRIMARY KEY, recorded_at TEXT, value REAL);
        INSERT INTO paper_account VALUES (1, 50000, '2026-12-01T10:00:00+00:00');
        INSERT INTO paper_trades VALUES (1, 'b1', 'MOVE_TO_SAVINGS', 'SAVINGS', 12500,
            NULL, NULL, NULL, '2026-12-01T10:01:00+00:00');
        INSERT INTO paper_values VALUES (1, '2026-12-01T10:01:00+00:00', 50000);
    """)
    db.commit()
    db.close()


def test_first_account_inherits_the_old_practice_portfolio(tmp_path):
    market = tmp_path / "market_data.sqlite3"
    _legacy_market_db(market)
    before = market.read_bytes()
    path = tmp_path / "users.sqlite3"

    first = create_user("first", "first-password", path, legacy_path=market).user_id
    second = create_user("second", "second-password", path, legacy_path=market).user_id

    account = paper.read_account(first, path)
    assert account.initial_cash == 50_000
    assert account.cash == 37_500 and account.savings == 12_500
    assert paper.read_account(second, path) is None  # copied once, to the first account only
    assert market.read_bytes() == before  # the market database is only read
