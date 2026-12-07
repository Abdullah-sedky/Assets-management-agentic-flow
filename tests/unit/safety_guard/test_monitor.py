import threading

import pytest

from wealth_investor.agents.decision_agent import (
    ActionType, DecisionPlan, ProposedAction, UserProfile,
)
from wealth_investor.agents.safety_guard import GuardStatus, review_plan
from wealth_investor.agents.safety_guard import Monitor as monitor
from wealth_investor.data_agents import store as market_store
from wealth_investor.portfolio import paper
from wealth_investor.users import store as users_store
from wealth_investor.users.accounts import create_user, save_goal

PROFILE = UserProfile(balance=1000, max_per_transaction=500, max_asset_share=1.0, stop_loss=0.10)


def set_close(market_db, price, date="2026-12-01"):
    with market_store.connect(market_db) as db:
        db.execute("INSERT OR REPLACE INTO daily_history VALUES (?, 'AAPL', ?, ?, 0)",
                   (date, price, price))


@pytest.fixture
def dbs(tmp_path):
    users_db, market_db = tmp_path / "users.sqlite3", tmp_path / "market.sqlite3"
    user = create_user("mekawy", "a-long-password", users_db, legacy_path=None)
    save_goal(user.user_id, "moderate", PROFILE, users_db)
    paper.start(user.user_id, 1000, users_db)
    with users_store.connect(users_db) as db:  # $800 of AAPL at $100 = 8 shares, $200 cash
        db.execute("""INSERT INTO paper_trades (user_id, batch_id, action, symbol, amount, shares,
                      price, price_at, recorded_at) VALUES (?, 'b1', 'BUY', 'AAPL', 800, 8, 100,
                      '2026-11-30T21:00:00+00:00', '2026-11-30T21:00:00+00:00')""", (user.user_id,))
    set_close(market_db, 100)
    return user.user_id, users_db, market_db


def test_evaluate_matches_safety_guard_rule():
    s = monitor.evaluate(1000, 0.10, None, "t0")
    assert monitor.evaluate(901, 0.10, s, "t1").halted is False
    assert monitor.evaluate(900, 0.10, s, "t1").halted is True  # exactly 10% halts (>=)


def test_live_fall_halts_and_halt_is_sticky(dbs):
    uid, users_db, market_db = dbs
    assert monitor.check_user(uid, users_db, market_db).halted is False

    set_close(market_db, 87.5, "2026-12-02")  # 8 * 87.5 + 200 = 900 -> down 10%
    state = monitor.check_user(uid, users_db, market_db)
    assert state.halted and state.peak_value == 1000
    assert monitor.is_halted(uid, users_db)

    set_close(market_db, 120, "2026-12-03")  # price recovers: halt must stay
    assert monitor.check_user(uid, users_db, market_db).halted is True


def test_safety_guard_blocks_while_halted(dbs):
    uid, users_db, market_db = dbs
    set_close(market_db, 80)
    monitor.check_user(uid, users_db, market_db)

    account = paper.read_account(uid, users_db)
    portfolio = account.portfolio(paper.saved_quotes(market_db),
                                  halted=monitor.is_halted(uid, users_db))
    plan = DecisionPlan(status="PROPOSED", risk_level=PROFILE.risk_level, risk_aversion=3.0, actions=[
        ProposedAction(action=ActionType.SELL, symbol="AAPL", amount=100, reason="t")])
    report = review_plan(plan, PROFILE, portfolio, {"AAPL": "stock"})  # no peak passed
    assert report.status == GuardStatus.HALTED


def test_resume_clears_halt_and_resets_peak(dbs):
    uid, users_db, market_db = dbs
    set_close(market_db, 80)
    monitor.check_user(uid, users_db, market_db)
    monitor.resume_trading(uid, users_db, market_db)
    assert not monitor.is_halted(uid, users_db)
    assert monitor.guard_state(uid, users_db).peak_value == pytest.approx(840)
    assert monitor.check_user(uid, users_db, market_db).halted is False


def test_loss_before_monitor_started_still_counts(dbs):
    uid, users_db, market_db = dbs
    set_close(market_db, 80)  # first ever tick is already 16% below the $1000 start
    assert monitor.check_user(uid, users_db, market_db).halted is True


def test_unvaluable_user_is_skipped_not_halted(dbs, tmp_path):
    _, users_db, market_db = dbs
    other = create_user("nogoal", "a-long-password", users_db, legacy_path=None)
    paper.start(other.user_id, 1000, users_db)  # no saved goal -> no stop-loss
    assert monitor.check_user(other.user_id, users_db, market_db) is None
    assert not monitor.is_halted(other.user_id, users_db)
    assert market_store.latest_heartbeats(market_db)["safety_guard"][1] == "error"


def test_run_forever_announces_halt_once(dbs):
    uid, users_db, market_db = dbs
    seen, stop = [], threading.Event()
    set_close(market_db, 80)

    def on_halt(user_id, state):
        seen.append(user_id)
        stop.set()

    t = threading.Thread(target=monitor.run_forever,
                         kwargs=dict(interval=0.05, users_db=users_db, market_db=market_db,
                                     on_halt=on_halt, stop=stop))
    t.start()
    t.join(5)
    assert seen == [uid]
