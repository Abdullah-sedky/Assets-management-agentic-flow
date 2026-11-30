"""The block-to-revise loop: shrink, drop, halt, and never loop forever."""

import pytest

from wealth_investor.agents.decision_agent import (
    ActionType,
    DecisionPlan,
    PortfolioState,
    ProposedAction,
    UserProfile,
)
from wealth_investor.agents.safety_guard import GuardStatus
from wealth_investor.pipeline import loop as loop_module
from wealth_investor.pipeline import run_guarded_loop

ASSET_TYPES = {
    "SPY": "market_etf",
    "QQQ": "growth_etf",
    "VNQ": "real_estate_etf",
    "GLD": "commodity_etf",
}


@pytest.fixture
def sara():
    return UserProfile(
        balance=100_000,
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
    )


def make_plan(*actions):
    return DecisionPlan(
        status="PROPOSED", risk_level="moderate", risk_aversion=2.0, actions=list(actions)
    )


def buy(symbol, amount):
    return ProposedAction(action=ActionType.BUY, symbol=symbol, amount=amount, reason="test")


def sell(symbol, amount):
    return ProposedAction(action=ActionType.SELL, symbol=symbol, amount=amount, reason="test")


def test_clean_plan_is_approved_in_one_round(sara):
    result = run_guarded_loop(
        make_plan(buy("SPY", 10_000)), sara, PortfolioState(cash=100_000), ASSET_TYPES
    )

    assert result.report.status == GuardStatus.APPROVED
    assert result.rounds == 1


def test_oversized_buy_is_shrunk_then_approved(sara):
    result = run_guarded_loop(
        make_plan(buy("SPY", 30_000)), sara, PortfolioState(cash=100_000), ASSET_TYPES
    )

    assert result.report.status == GuardStatus.APPROVED
    assert result.rounds == 2
    assert result.report.approved_actions[-1].amount == 20_000


def test_buy_paid_by_an_earlier_sale_is_shrunk_to_the_cash_that_sale_freed(sara):
    # GLD (10,000) is sold first, so only 10,000 cash is free for the 15,000
    # SPY buy. The loop must revise with the cash at that point (10,000),
    # not the starting cash (0), which would drop the buy.
    portfolio = PortfolioState(cash=0, holdings={"GLD": 10_000, "VNQ": 90_000})

    result = run_guarded_loop(
        make_plan(sell("GLD", 10_000), buy("SPY", 15_000)), sara, portfolio, ASSET_TYPES
    )

    assert result.report.status == GuardStatus.APPROVED

    bought = [a for a in result.report.approved_actions if a.action == ActionType.BUY]
    assert [(a.symbol, a.amount) for a in bought] == [("SPY", 10_000)]


def test_two_blocked_actions_are_fixed_one_per_round(sara):
    plan = make_plan(buy("SPY", 30_000), buy("QQQ", 25_000))

    result = run_guarded_loop(plan, sara, PortfolioState(cash=100_000), ASSET_TYPES)

    assert result.report.status == GuardStatus.APPROVED
    assert result.rounds == 3
    assert [a.amount for a in result.report.approved_actions] == [20_000, 20_000]


def test_disallowed_asset_is_dropped(sara):
    # Commodities are not allowed, so no smaller amount can fix this buy.
    portfolio = PortfolioState(cash=100_000)

    result = run_guarded_loop(
        make_plan(buy("GLD", 5_000), buy("SPY", 5_000)), sara, portfolio, ASSET_TYPES
    )

    assert result.report.status == GuardStatus.APPROVED
    assert [a.symbol for a in result.report.approved_actions] == ["SPY"]
    assert result.plan.actions[0].action == ActionType.NO_ACTION


def test_halted_plan_stops_without_revising(sara):
    # 88,000 is 12% below the 100,000 peak, past the 10% stop-loss.
    result = run_guarded_loop(
        make_plan(buy("SPY", 1_000)),
        sara,
        PortfolioState(cash=88_000),
        ASSET_TYPES,
        peak_value=100_000,
    )

    assert result.report.status == GuardStatus.HALTED
    assert result.rounds == 1
    assert result.report.trading_halted is True


def test_original_plan_is_not_changed(sara):
    plan = make_plan(buy("SPY", 30_000))

    run_guarded_loop(plan, sara, PortfolioState(cash=100_000), ASSET_TYPES)

    assert plan.actions[0].amount == 30_000


def test_a_revision_that_changes_nothing_raises(sara, monkeypatch):
    monkeypatch.setattr(loop_module, "revise_action", lambda request, profile, portfolio: request.action)

    with pytest.raises(RuntimeError, match="changed nothing"):
        run_guarded_loop(
            make_plan(buy("SPY", 30_000)), sara, PortfolioState(cash=100_000), ASSET_TYPES
        )
