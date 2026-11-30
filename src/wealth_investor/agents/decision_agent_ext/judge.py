"""The Decision Agent as judge of the Bull/Bear debate.

Five-level scale in the style of TradingAgents' Research Manager
(TauricResearch, Apache-2.0); the rating is computed, not generated.
"""

from __future__ import annotations

from wealth_investor.common.config import RATING_ORDER


def rate(bull: float, bear: float) -> str:
    """Turn the two final debate scores into a rating."""

    net = (bull - bear) / max(bull + bear, 1e-9)

    if net >= 0.5:
        return "Buy"
    if net >= 0.2:
        return "Overweight"
    if net > -0.2:
        return "Hold"
    if net > -0.5:
        return "Underweight"
    return "Sell"


def rating_distance(a: str, b: str) -> int:
    """How many levels apart two ratings are (used by the order test)."""

    return abs(RATING_ORDER.index(a) - RATING_ORDER.index(b))
