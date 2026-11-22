"""Test the main Decision Agent: plans, NO_ACTION cases and revisions."""

import pandas as pd
import pytest

from wealth_investor.agents.decision_agent import (
    SAVINGS,
    ActionType,
    PortfolioState,
    RevisionRequest,
    RiskLevel,
    RuleCode,
    load_asset_types,
    load_savings_rate,
    make_decisions,
    revise_action,
)



# Fixed settings so tests do not depend on the config files
ASSET_TYPES = {
    "SPY": "market_etf",
    "QQQ": "growth_etf",
    "VNQ": "real_estate_etf",
    "GLD": "commodity_etf",
    "AAPL": "stock",
}

SAVINGS_RATE = 0.0176


def plan_for(analysis, profile, portfolio=None):
    return make_decisions(
        analysis, profile, portfolio,
        asset_types=ASSET_TYPES, savings_rate=SAVINGS_RATE,
    )


def test_sara_plan(analysis, sara):

    plan = plan_for(analysis, sara)
    amounts = {a.symbol: a.amount for a in plan.actions}

    assert plan.status == "PROPOSED"
    assert amounts == {
        "QQQ": 20_000, "SPY": 20_000, "AAPL": 20_000, SAVINGS: 40_000,
    }
    assert plan.cash_left == pytest.approx(0)
    assert "GLD" in plan.skipped and "VNQ" in plan.skipped


def test_every_action_has_a_reason(analysis, sara):

    for action in plan_for(analysis, sara).actions:
        assert action.reason
        assert action.symbol in action.reason or action.symbol == SAVINGS


def test_conservative_buys_fewer_stocks_than_aggressive(analysis, sara):

    def invested(level):
        plan = plan_for(analysis, sara.model_copy(update={"risk_level": RiskLevel(level)}))
        return sum(a.amount for a in plan.actions if a.action == ActionType.BUY)

    assert invested("conservative") < invested("aggressive")


def test_sells_come_before_buys(analysis, sara):

    portfolio = PortfolioState(cash=70_000, holdings={"GLD": 30_000})
    plan = plan_for(analysis, sara, portfolio)
    kinds = [a.action for a in plan.actions]

    assert kinds[0] == ActionType.SELL
    assert plan.actions[0].symbol == "GLD"
    assert plan.actions[0].amount == pytest.approx(20_000)
    assert ActionType.SELL not in kinds[1:]


def test_spending_never_exceeds_cash_plus_sales(analysis, sara):

    portfolio = PortfolioState(cash=70_000, holdings={"GLD": 30_000})
    plan = plan_for(analysis, sara, portfolio)

    sold = sum(a.amount for a in plan.actions if a.action == ActionType.SELL)
    spent = sum(
        a.amount for a in plan.actions
        if a.action in (ActionType.BUY, ActionType.MOVE_TO_SAVINGS)
    )

    assert spent <= portfolio.cash + sold + 0.01


@pytest.mark.parametrize("table", [
    pd.DataFrame(),
    pd.DataFrame({"symbol": ["SPY"]}),  # missing columns
])
def test_no_usable_analysis_means_no_action(table, sara):

    plan = plan_for(table, sara)

    assert plan.status == "NO_ACTION"
    assert plan.actions[0].action == ActionType.NO_ACTION


def test_halted_trading_means_no_action(analysis, sara):

    portfolio = PortfolioState(cash=90_000, trading_halted=True)

    assert plan_for(analysis, sara, portfolio).status == "NO_ACTION"


def test_revision_cuts_amount_to_the_limit(analysis, sara):

    big_buy = plan_for(analysis, sara).actions[0].model_copy(update={"amount": 30_000})
    request = RevisionRequest(
        action=big_buy, rule=RuleCode.TRANSACTION_LIMIT, message="over 20,000",
    )

    revised = revise_action(request, sara, PortfolioState(cash=sara.balance))

    assert revised.action == ActionType.BUY
    assert revised.amount == pytest.approx(20_000)
    assert "Revised" in revised.reason


def test_revision_uses_guard_hint(analysis, sara):

    buy = plan_for(analysis, sara).actions[0]
    request = RevisionRequest(
        action=buy, rule=RuleCode.ASSET_SHARE_LIMIT,
        message="too much in one asset", max_allowed_amount=8_000,
    )

    assert revise_action(request, sara, PortfolioState(cash=sara.balance)).amount == 8_000


def test_revision_never_increases_amount(analysis, sara):

    buy = plan_for(analysis, sara).actions[0].model_copy(update={"amount": 500})
    request = RevisionRequest(
        action=buy, rule=RuleCode.TRANSACTION_LIMIT,
        message="test", max_allowed_amount=10_000,
    )

    assert revise_action(request, sara, PortfolioState(cash=sara.balance)).amount == 500


@pytest.mark.parametrize("rule", [RuleCode.ASSET_NOT_ALLOWED, RuleCode.STOP_LOSS_HALT])
def test_unfixable_rules_drop_the_action(analysis, sara, rule):

    buy = plan_for(analysis, sara).actions[0]
    request = RevisionRequest(action=buy, rule=rule, message="blocked")

    revised = revise_action(request, sara, PortfolioState(cash=sara.balance))

    assert revised.action == ActionType.NO_ACTION
    assert revised.amount == 0


def test_config_loaders_read_repo_configs():

    asset_types = load_asset_types()

    assert asset_types["AAPL"] == "stock"
    assert asset_types["VNQ"] == "real_estate_etf"

    assert load_savings_rate(50) == 0.0  # below the lowest tier
    assert load_savings_rate(1_000) == pytest.approx(0.0166073)
    assert load_savings_rate(100_000) == pytest.approx(0.0176073)  # top tier
