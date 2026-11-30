"""Apply debate ratings by changing the Decision Agent's INPUT, not its code.

The existing allocator reads `predicted_next_return` from the analysis table.
Before calling it unchanged, each asset's return is adjusted by its rating:
  - Buy / Overweight / Hold / Underweight: positive returns are multiplied by
    RATING_MULT; negative returns are divided by it (so a Buy makes a loss
    forecast smaller and an Underweight makes it bigger, never the reverse).
  - Sell: the return is set so low that the asset cannot beat savings. The
    existing agent then skips it and sells any holding. (Dropping the row
    instead would make the existing agent keep a held asset "frozen".)
"""

from __future__ import annotations

import pandas as pd

from wealth_investor.agents.decision_agent import (
    DecisionPlan,
    PortfolioState,
    UserProfile,
    make_decisions,
)
from wealth_investor.common.config import RATING_MULT

SELL_DAILY_RETURN = -0.01  # about -250% a year: never beats savings
SELL_REASON = "rated Sell by the Bull/Bear debate"


def apply_ratings(analysis: pd.DataFrame, ratings: dict[str, str]) -> pd.DataFrame:
    """A copy of the analysis table with ratings applied to predicted_next_return."""

    if analysis is None or analysis.empty or not ratings:
        return analysis

    adjusted = analysis.copy()
    adjusted["predicted_next_return"] = adjusted["predicted_next_return"].astype(float)

    for index, row in adjusted.iterrows():
        rating = ratings.get(row["symbol"])

        if rating is None:
            continue

        if rating == "Sell":
            adjusted.at[index, "predicted_next_return"] = SELL_DAILY_RETURN
            continue

        multiplier = RATING_MULT[rating]
        value = float(row["predicted_next_return"])
        adjusted.at[index, "predicted_next_return"] = (
            value * multiplier if value >= 0 else value / multiplier
        )

    return adjusted


def make_debate_aware_decisions(
    analysis: pd.DataFrame,
    ratings: dict[str, str],
    profile: UserProfile,
    portfolio: PortfolioState | None = None,
    **kwargs,
) -> DecisionPlan:
    """Call the existing make_decisions on rating-adjusted input."""

    plan = make_decisions(apply_ratings(analysis, ratings), profile, portfolio, **kwargs)

    sold_by_debate = {s for s, r in ratings.items() if r == "Sell"}
    if not sold_by_debate:
        return plan

    # Say the real reason in the skipped list (new copy; plan logic untouched)
    skipped = dict(plan.skipped)
    for symbol in sold_by_debate:
        if symbol in skipped and "allowed" not in skipped[symbol]:
            skipped[symbol] = SELL_REASON

    return plan.model_copy(update={"skipped": skipped})
