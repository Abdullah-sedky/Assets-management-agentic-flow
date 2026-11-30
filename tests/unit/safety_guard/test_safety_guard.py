"""Safety Guard: each user rule approves or blocks, and a real plan passes."""

import pandas as pd
import pytest

from wealth_investor.agents.decision_agent import (
    SAVINGS,
    ActionType,
    DecisionPlan,
    PortfolioState,
    ProposedAction,
    RiskLevel,
    RuleCode,
    UserProfile,
    make_decisions,
    revise_action,
)
from wealth_investor.agents.safety_guard import GuardStatus, check_action, review_plan


ASSET_TYPES = {
    "SPY": "market_etf",
    "QQQ": "growth_etf",
    "VNQ": "real_estate_etf",
    "GLD": "commodity_etf",
    "AAPL": "stock",
}

ANALYSIS = pd.DataFrame({
    "symbol": ["SPY", "QQQ", "VNQ", "GLD", "AAPL"],
    "predicted_next_return": [0.0004, 0.0006, 0.0002, 0.0005, 0.0008],
    "annual_volatility": [0.16, 0.22, 0.20, 0.15, 0.28],
    "maximum_drawdown": [0.10, 0.15, 0.18, 0.08, 0.22],
})


@pytest.fixture
def sara():
    return UserProfile(
        balance=100_000,
        risk_level="moderate",
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
        allowed_categories=["stocks", "property_funds", "savings"],
    )


def _buy(symbol, amount):
    return ProposedAction(
        action=ActionType.BUY, symbol=symbol, amount=amount, reason="test buy",
    )


def _plan(*actions):
    return DecisionPlan(
        status="PROPOSED",
        risk_level=RiskLevel.MODERATE,
        risk_aversion=2.0,
        actions=list(actions),
    )


def test_decision_plan_for_sara_is_approved(sara):
    portfolio = PortfolioState(cash=sara.balance)
    plan = make_decisions(
        ANALYSIS, sara, portfolio, asset_types=ASSET_TYPES, savings_rate=0.0176,
    )

    report = review_plan(plan, sara, portfolio, ASSET_TYPES)

    assert report.status == "APPROVED"
    assert report.request is None
    assert report.trading_halted is False
    assert [a.symbol for a in report.approved_actions] == [
        "QQQ", "SPY", "AAPL", SAVINGS,
    ]


def test_buy_over_the_transaction_limit_is_blocked(sara):
    portfolio = PortfolioState(cash=sara.balance)
    report = review_plan(_plan(_buy("SPY", 30_000)), sara, portfolio, ASSET_TYPES)

    assert report.status == "BLOCKED"
    assert report.request.rule == RuleCode.TRANSACTION_LIMIT
    assert report.request.max_allowed_amount == 20_000


def test_revision_of_a_blocked_buy_then_passes(sara):
    portfolio = PortfolioState(cash=sara.balance)
    action = _buy("SPY", 30_000)
    report = review_plan(_plan(action), sara, portfolio, ASSET_TYPES)

    revised = revise_action(report.request, sara, portfolio)
    second = review_plan(_plan(revised), sara, portfolio, ASSET_TYPES)

    assert revised.amount == 20_000
    assert second.status == "APPROVED"


def test_buy_past_the_share_limit_is_blocked(sara):
    portfolio = PortfolioState(cash=65_000, holdings={"SPY": 35_000})
    report = review_plan(_plan(_buy("SPY", 10_000)), sara, portfolio, ASSET_TYPES)

    assert report.request.rule == RuleCode.ASSET_SHARE_LIMIT
    assert report.request.max_allowed_amount == pytest.approx(5_000)


def test_disallowed_buy_is_blocked_and_cannot_be_shrunk(sara):
    portfolio = PortfolioState(cash=sara.balance)
    report = review_plan(_plan(_buy("GLD", 1_000)), sara, portfolio, ASSET_TYPES)

    revised = revise_action(report.request, sara, portfolio)

    assert report.request.rule == RuleCode.ASSET_NOT_ALLOWED
    assert report.request.max_allowed_amount is None
    assert revised.action == ActionType.NO_ACTION


def test_selling_a_disallowed_holding_is_allowed(sara):
    portfolio = PortfolioState(cash=70_000, holdings={"GLD": 30_000})
    sell = ProposedAction(
        action=ActionType.SELL, symbol="GLD", amount=20_000, reason="exit gold",
    )

    assert check_action(sell, sara, portfolio, ASSET_TYPES) is None


def test_spend_past_cash_is_blocked(sara):
    # VNQ keeps the portfolio at 100,000 so the 40% share cap (40,000) is not
    # the rule that fires first. Only 5,000 of it is cash.
    portfolio = PortfolioState(cash=5_000, holdings={"VNQ": 95_000})
    report = review_plan(_plan(_buy("AAPL", 8_000)), sara, portfolio, ASSET_TYPES)

    assert report.request.rule == RuleCode.INSUFFICIENT_BALANCE
    assert report.request.max_allowed_amount == 5_000


def test_sell_past_the_holding_is_blocked(sara):
    portfolio = PortfolioState(cash=90_000, holdings={"AAPL": 10_000})
    sell = ProposedAction(
        action=ActionType.SELL, symbol="AAPL", amount=12_000, reason="too much",
    )

    request = check_action(sell, sara, portfolio, ASSET_TYPES)

    assert request.rule == RuleCode.INSUFFICIENT_BALANCE
    assert request.max_allowed_amount == 10_000


def test_a_sale_funds_a_later_buy(sara):
    # Cash is zero until GLD is sold. VNQ keeps the portfolio large enough
    # that a 20,000 SPY buy stays inside the 40% share cap.
    portfolio = PortfolioState(cash=0, holdings={"GLD": 20_000, "VNQ": 80_000})
    sell = ProposedAction(
        action=ActionType.SELL, symbol="GLD", amount=20_000, reason="raise cash",
    )
    report = review_plan(_plan(sell, _buy("SPY", 20_000)), sara, portfolio, ASSET_TYPES)

    assert report.status == "APPROVED"
    assert [a.action for a in report.approved_actions] == [
        ActionType.SELL, ActionType.BUY,
    ]


def test_savings_deposit_ignores_the_transaction_limit(sara):
    portfolio = PortfolioState(cash=sara.balance)
    deposit = ProposedAction(
        action=ActionType.MOVE_TO_SAVINGS,
        symbol=SAVINGS,
        amount=40_000,
        reason="park cash",
    )

    assert check_action(deposit, sara, portfolio, ASSET_TYPES) is None


def test_halted_portfolio_blocks_every_trade(sara):
    portfolio = PortfolioState(cash=90_000, trading_halted=True)
    report = review_plan(_plan(_buy("SPY", 1_000)), sara, portfolio, ASSET_TYPES)

    revised = revise_action(report.request, sara, portfolio)

    assert report.status == "HALTED"
    assert report.trading_halted is True
    assert report.request.rule == RuleCode.STOP_LOSS_HALT
    assert revised.action == ActionType.NO_ACTION


def test_a_ten_percent_drop_from_the_peak_halts(sara):
    portfolio = PortfolioState(cash=90_000)
    report = review_plan(
        _plan(_buy("SPY", 1_000)), sara, portfolio, ASSET_TYPES, peak_value=100_000,
    )

    assert report.status == "HALTED"
    assert "10%" in report.message


def test_a_smaller_drop_does_not_halt(sara):
    portfolio = PortfolioState(cash=95_000)
    report = review_plan(
        _plan(_buy("SPY", 1_000)), sara, portfolio, ASSET_TYPES, peak_value=100_000,
    )

    assert report.status == "APPROVED"
    assert report.trading_halted is False


def test_no_action_while_halted_is_not_a_block(sara):
    portfolio = PortfolioState(cash=90_000, trading_halted=True)
    waiting = ProposedAction(
        action=ActionType.NO_ACTION, amount=0, reason="waiting for the user",
    )
    report = review_plan(_plan(waiting), sara, portfolio, ASSET_TYPES)

    assert report.status == "APPROVED"
    assert report.trading_halted is True
    assert report.request is None


def test_disallowed_asset_is_reported_before_its_size(sara):
    portfolio = PortfolioState(cash=1_000)
    report = review_plan(_plan(_buy("GLD", 50_000)), sara, portfolio, ASSET_TYPES)

    assert report.request.rule == RuleCode.ASSET_NOT_ALLOWED


def test_status_is_an_enum_that_still_equals_its_text(sara):
    report = review_plan(_plan(_buy("SPY", 1_000)), sara, PortfolioState(cash=sara.balance), ASSET_TYPES)

    assert report.status is GuardStatus.APPROVED
    assert report.status == "APPROVED"


def test_buy_with_the_savings_symbol_is_rejected_as_malformed(sara):
    portfolio = PortfolioState(cash=sara.balance)

    with pytest.raises(ValueError):
        check_action(_buy(SAVINGS, 30_000), sara, portfolio, ASSET_TYPES)


def test_move_to_savings_with_a_stock_symbol_is_rejected_as_malformed(sara):
    portfolio = PortfolioState(cash=sara.balance)
    bad = ProposedAction(
        action=ActionType.MOVE_TO_SAVINGS, symbol="SPY", amount=10_000, reason="bad",
    )

    with pytest.raises(ValueError):
        check_action(bad, sara, portfolio, ASSET_TYPES)


def test_action_without_a_symbol_is_rejected_as_malformed(sara):
    portfolio = PortfolioState(cash=sara.balance)
    bad = ProposedAction(action=ActionType.BUY, amount=1_000, reason="no symbol")

    with pytest.raises(ValueError):
        check_action(bad, sara, portfolio, ASSET_TYPES)


def test_block_reports_the_portfolio_after_earlier_approved_actions(sara):
    # GLD is sold first (+20,000 cash), then a 30,000 SPY buy breaks the limit.
    portfolio = PortfolioState(cash=0, holdings={"GLD": 20_000, "VNQ": 80_000})
    sell = ProposedAction(
        action=ActionType.SELL, symbol="GLD", amount=20_000, reason="raise cash",
    )
    report = review_plan(_plan(sell, _buy("SPY", 30_000)), sara, portfolio, ASSET_TYPES)

    assert report.status == GuardStatus.BLOCKED
    assert report.portfolio_at_block.cash == 20_000
    assert report.portfolio_at_block.holdings["GLD"] == 0
    # the caller's own portfolio is untouched
    assert portfolio.cash == 0


def test_revision_with_portfolio_at_block_keeps_the_sale_cash(sara):
    # GLD (10,000) is sold first, so 10,000 cash is free. The 15,000 SPY buy is
    # then blocked for lack of cash. Revising with the portfolio at the block
    # gives a 10,000 buy. Revising with the original portfolio (0 cash) would
    # wrongly drop the buy.
    portfolio = PortfolioState(cash=0, holdings={"GLD": 10_000, "VNQ": 90_000})
    sell = ProposedAction(
        action=ActionType.SELL, symbol="GLD", amount=10_000, reason="raise cash",
    )
    first = review_plan(_plan(sell, _buy("SPY", 15_000)), sara, portfolio, ASSET_TYPES)

    assert first.request.rule == RuleCode.INSUFFICIENT_BALANCE

    revised = revise_action(first.request, sara, first.portfolio_at_block)
    wrong = revise_action(first.request, sara, portfolio)
    second = review_plan(_plan(sell, revised), sara, portfolio, ASSET_TYPES)

    assert revised.amount == 10_000
    assert wrong.action == ActionType.NO_ACTION
    assert second.status == GuardStatus.APPROVED


def test_without_a_peak_a_big_loss_is_not_noticed(sara):
    # Documents the limit: the guard only sees a drawdown when the caller
    # passes peak_value. The pipeline must do that.
    portfolio = PortfolioState(cash=70_000)
    report = review_plan(_plan(_buy("SPY", 1_000)), sara, portfolio, ASSET_TYPES)

    assert report.status == GuardStatus.APPROVED
