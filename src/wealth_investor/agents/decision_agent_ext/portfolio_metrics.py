"""Expected return, volatility and drawdown of the portfolio a plan leads to.

Simple weighted averages over the end-state holdings (no correlations), so the
risk figures are a cautious upper bound. Used to compare two plans.
"""

from __future__ import annotations

from dataclasses import dataclass

from wealth_investor.agents.decision_agent import (
    SAVINGS,
    ActionType,
    PortfolioState,
    ProposedAction,
)
from wealth_investor.common.schemas import AnalysisResult


@dataclass(frozen=True)
class PlanMetrics:
    expected_return: float
    volatility: float
    drawdown: float
    weights: dict[str, float]


def end_state(portfolio: PortfolioState, actions: list[ProposedAction]) -> dict[str, float]:
    """USD value per holding (plus SAVINGS and CASH) after the actions."""

    values = dict(portfolio.holdings)
    values[SAVINGS] = portfolio.savings
    cash = portfolio.cash

    for action in actions:
        symbol = action.symbol or ""
        if action.action in (ActionType.BUY, ActionType.MOVE_TO_SAVINGS):
            values[symbol] = values.get(symbol, 0.0) + action.amount
            cash -= action.amount
        elif action.action == ActionType.SELL:
            values[symbol] = max(values.get(symbol, 0.0) - action.amount, 0.0)
            cash += action.amount

    values["CASH"] = max(cash, 0.0)
    return values


def plan_metrics(values: dict[str, float], results: list[AnalysisResult],
                 savings_rate: float) -> PlanMetrics:
    total = sum(values.values()) or 1.0
    by_symbol = {r.symbol: r for r in results}
    weights = {k: v / total for k, v in values.items() if v > 0}

    ret = vol = dd = 0.0
    for symbol, w in weights.items():
        if symbol == SAVINGS:
            ret += w * savings_rate
        elif symbol in by_symbol:
            r = by_symbol[symbol]
            ret += w * r.expected_return
            vol += w * r.annual_volatility
            dd += w * r.max_drawdown

    return PlanMetrics(round(ret, 6), round(vol, 6), round(dd, 6), weights)
