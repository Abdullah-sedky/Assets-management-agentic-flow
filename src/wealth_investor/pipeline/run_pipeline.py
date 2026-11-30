"""Run one full decision round: prices -> analysis -> plan -> safety check.

    prices (daily table)
        -> Analysis Agent   : expected return and risk per asset
        -> Decision Agent   : proposed plan with reasons
        -> Safety Guard     : approve, or block -> revise -> check again

This does not place trades or save anything. It returns the checked plan and
the updated peak value, and the caller decides what to do with them.

The prices table needs the columns date, symbol, adjusted_close and
daily_return (the same table the Analysis Agent reads today).
"""

from dataclasses import dataclass
from typing import Callable

import pandas as pd

from wealth_investor.agents.analysis_agent import analyze_assets
from wealth_investor.agents.decision_agent import (
    DecisionPlan,
    PortfolioState,
    UserProfile,
    load_asset_types,
    load_savings_rate,
    make_decisions,
)
from wealth_investor.agents.safety_guard import GuardReport, GuardStatus

from .loop import run_guarded_loop


@dataclass(frozen=True)
class PipelineResult:
    """Everything one round produced."""

    status: GuardStatus  # APPROVED, BLOCKED or HALTED (see report)
    plan: DecisionPlan  # the plan the Safety Guard last checked
    report: GuardReport
    rounds: int  # how many times the Safety Guard checked the plan
    peak_value: float  # highest portfolio value so far; pass it to the next round
    trading_halted: bool  # keep this on the portfolio until the user resumes
    analysis: pd.DataFrame | None
    analysis_error: str | None = None

    @property
    def approved_actions(self):
        """Actions that are safe to carry out (empty if halted or nothing to do)."""

        if self.status != GuardStatus.APPROVED:
            return []

        return list(self.report.approved_actions)


def run_pipeline(
    prices: pd.DataFrame,
    profile: UserProfile,
    portfolio: PortfolioState | None = None,
    peak_value: float | None = None,
    asset_types: dict[str, str] | None = None,
    savings_rate: float | None = None,
    llm: Callable[[str], str] | None = None,
) -> PipelineResult:
    """Run analysis, decision and safety check once."""

    if portfolio is None:
        portfolio = PortfolioState(cash=profile.balance)

    if asset_types is None:
        asset_types = load_asset_types()

    if savings_rate is None:
        savings_rate = load_savings_rate(profile.balance)

    # The stop-loss measures the fall from the highest value ever seen
    peak = max(peak_value or 0.0, portfolio.total_value())

    # 1. Analysis Agent. Bad or missing data must not stop the safety check,
    #    so the Decision Agent gets nothing and plans NO_ACTION.
    analysis = None
    analysis_error = None

    try:
        analysis = analyze_assets(prices)
    except ValueError as error:
        analysis_error = str(error)

    # 2. Decision Agent
    plan = make_decisions(
        analysis,
        profile,
        portfolio,
        asset_types=asset_types,
        savings_rate=savings_rate,
        llm=llm,
    )

    # 3. Safety Guard with the block-to-revise loop
    loop = run_guarded_loop(plan, profile, portfolio, asset_types, peak)

    return PipelineResult(
        status=loop.report.status,
        plan=loop.plan,
        report=loop.report,
        rounds=loop.rounds,
        peak_value=peak,
        trading_halted=loop.report.trading_halted,
        analysis=analysis,
        analysis_error=analysis_error,
    )
