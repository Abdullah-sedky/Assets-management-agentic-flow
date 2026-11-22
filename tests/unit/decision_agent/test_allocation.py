"""Test scoring and allocation math."""

import pytest

from wealth_investor.agents.decision_agent.allocation import (
    RISK_AVERSION,
    allocate,
    choose_candidates,
    risk_label,
    savings_score,
    score_assets,
)
from wealth_investor.agents.decision_agent.schemas import (
    SAVINGS,
    PortfolioState,
    RiskLevel,
)



def test_lambda_is_higher_for_safer_users():
    assert (
        RISK_AVERSION[RiskLevel.CONSERVATIVE]
        > RISK_AVERSION[RiskLevel.MODERATE]
        > RISK_AVERSION[RiskLevel.AGGRESSIVE]
    )


def test_risk_labels():
    assert risk_label(0.05) == "low"
    assert risk_label(0.18) == "medium"
    assert risk_label(0.30) == "high"


def test_utility_is_return_minus_lambda_times_variance(analysis, asset_types):

    scores = score_assets(analysis, asset_types, RiskLevel.MODERATE)
    spy = next(s for s in scores if s.symbol == "SPY")

    # 0.0004 * 252 - 2 * 0.16^2
    assert spy.expected_return == pytest.approx(0.1008)
    assert spy.utility == pytest.approx(0.1008 - 2 * 0.16 ** 2)


def test_scores_are_sorted_best_first(analysis, asset_types):

    scores = score_assets(analysis, asset_types, RiskLevel.MODERATE)
    utilities = [s.utility for s in scores]

    assert utilities == sorted(utilities, reverse=True)


def test_missing_columns_raise(analysis, asset_types):

    with pytest.raises(ValueError):
        score_assets(analysis.drop(columns="annual_volatility"), asset_types, RiskLevel.MODERATE)


def test_rows_with_missing_numbers_are_skipped(analysis, asset_types):

    analysis.loc[analysis["symbol"] == "SPY", "predicted_next_return"] = float("nan")

    scores = score_assets(analysis, asset_types, RiskLevel.MODERATE)

    assert "SPY" not in {s.symbol for s in scores}


def test_disallowed_and_weak_assets_are_skipped(analysis, sara, asset_types, savings_rate):

    scores = score_assets(analysis, asset_types, sara.risk_level)
    candidates, skipped = choose_candidates(scores, sara, savings_score(savings_rate))

    symbols = [c.symbol for c in candidates]

    assert "GLD" in skipped  # commodities not allowed
    assert "VNQ" in skipped  # does not beat savings after risk
    assert symbols[-1] == SAVINGS  # savings ranks last


def test_limits_are_respected(analysis, sara, asset_types, savings_rate):

    scores = score_assets(analysis, asset_types, sara.risk_level)
    candidates, _ = choose_candidates(scores, sara, savings_score(savings_rate))
    portfolio = PortfolioState(cash=sara.balance)

    targets, cash_left = allocate(candidates, sara, portfolio)

    for symbol, value in targets.items():
        assert value <= 0.40 * sara.balance + 0.01
        if symbol != SAVINGS:
            assert value <= sara.max_per_transaction + 0.01

    # Nothing created or lost, and cash never negative
    assert cash_left >= 0
    assert sum(targets.values()) + cash_left == pytest.approx(sara.balance)


def test_share_limit_when_transaction_limit_is_loose(analysis, sara, asset_types, savings_rate):

    loose = sara.model_copy(update={"max_per_transaction": 1_000_000})
    scores = score_assets(analysis, asset_types, loose.risk_level)
    candidates, _ = choose_candidates(scores, loose, savings_score(savings_rate))

    targets, _ = allocate(candidates, loose, PortfolioState(cash=loose.balance))

    assert max(targets.values()) <= 40_000 + 0.01
    assert targets["QQQ"] == pytest.approx(40_000)


def test_selling_is_limited_to_one_transaction(analysis, sara, asset_types, savings_rate):

    # Holding 50,000 of a disallowed asset: only 20,000 can be sold this round
    portfolio = PortfolioState(cash=50_000, holdings={"GLD": 50_000})
    scores = score_assets(analysis, asset_types, sara.risk_level)
    candidates, _ = choose_candidates(scores, sara, savings_score(savings_rate))

    targets, cash_left = allocate(candidates, sara, portfolio)

    assert targets["GLD"] == pytest.approx(30_000)
    assert cash_left >= 0
    assert sum(targets.values()) + cash_left == pytest.approx(100_000)


def test_frozen_holdings_are_not_touched(analysis, sara, asset_types, savings_rate):

    portfolio = PortfolioState(cash=90_000, holdings={"TSLA": 10_000})
    scores = score_assets(analysis, asset_types, sara.risk_level)
    candidates, _ = choose_candidates(scores, sara, savings_score(savings_rate))

    targets, _ = allocate(candidates, sara, portfolio, frozen={"TSLA"})

    assert targets["TSLA"] == pytest.approx(10_000)
