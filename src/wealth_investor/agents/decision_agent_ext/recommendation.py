"""One recommendation that relaxes ONE soft user constraint (section 5b).

Soft constraints (user preferences) may be relaxed one at a time:
  - risk level one step up
  - one excluded asset category allowed
  - max share per asset +10 points
Hard constraints (the Safety Guard's rules) are never broken: every candidate
plan goes through the existing Safety Guard under the relaxed profile, and
only plans it fully approves are considered. The best gain in expected return
per unit of added volatility wins, and only if the gain is >= 1 point a year.
It is never applied automatically.
"""

from __future__ import annotations

import pandas as pd

from wealth_investor.agents.decision_agent import PortfolioState, RiskLevel, UserProfile
from wealth_investor.agents.decision_agent.allocation import CATEGORY_OF_ASSET_TYPE
from wealth_investor.common.config import MIN_RETURN_GAIN, SHARE_CAP_STEP
from wealth_investor.common.schemas import AnalysisResult, OutsideConstraintRecommendation

from .debate_aware import make_debate_aware_decisions
from .guard_loop import negotiate
from .portfolio_metrics import end_state, plan_metrics

RISK_UP = {RiskLevel.CONSERVATIVE: RiskLevel.MODERATE, RiskLevel.MODERATE: RiskLevel.AGGRESSIVE}


def soft_relaxations(profile: UserProfile, asset_types: dict[str, str],
                     symbols: list[str]) -> list[tuple[str, dict]]:
    """Every single-constraint relaxation worth trying: (label, profile update)."""

    options: list[tuple[str, dict]] = []

    if profile.risk_level in RISK_UP:
        new = RISK_UP[profile.risk_level]
        options.append((f"risk_level: {profile.risk_level.value} -> {new.value}",
                        {"risk_level": new}))

    excluded: dict[str, list[str]] = {}
    for symbol in symbols:
        category = CATEGORY_OF_ASSET_TYPE.get(asset_types.get(symbol, ""))
        if category and category not in profile.allowed_categories:
            excluded.setdefault(category, []).append(symbol)
    for category, members in sorted(excluded.items()):
        options.append((f"allow {category} ({', '.join(members)})",
                        {"allowed_categories": [*profile.allowed_categories, category]}))

    if profile.max_asset_share < 1.0:
        new_cap = round(min(profile.max_asset_share + SHARE_CAP_STEP, 1.0), 4)
        options.append((f"max_asset_share: {profile.max_asset_share:.0%} -> {new_cap:.0%}",
                        {"max_asset_share": new_cap}))

    return options


def recommend(
    analysis: pd.DataFrame,
    ratings: dict[str, str],
    results: list[AnalysisResult],
    profile: UserProfile,
    portfolio: PortfolioState,
    base_actions: list,
    asset_types: dict[str, str],
    savings_rate: float,
    peak_value: float | None = None,
) -> tuple[OutsideConstraintRecommendation | None, str]:
    """Return the best recommendation (or None) and a one-line note."""

    base = plan_metrics(end_state(portfolio, base_actions), results, savings_rate)
    best: tuple[float, OutsideConstraintRecommendation] | None = None
    symbols = [r.symbol for r in results]

    for label, update in soft_relaxations(profile, asset_types, symbols):
        relaxed = profile.model_copy(update=update)
        plan = make_debate_aware_decisions(
            analysis, ratings, relaxed, portfolio,
            asset_types=asset_types, savings_rate=savings_rate,
        )
        if plan.status != "PROPOSED":
            continue

        outcome = negotiate(plan, relaxed, portfolio, asset_types, peak_value)
        if outcome.status != "APPROVED":
            continue

        m = plan_metrics(end_state(portfolio, outcome.approved_actions), results, savings_rate)
        d_ret, d_vol, d_dd = m.expected_return - base.expected_return, \
            m.volatility - base.volatility, m.drawdown - base.drawdown
        if d_ret < MIN_RETURN_GAIN:
            continue

        merit = d_ret / d_vol if d_vol > 1e-9 else float("inf")
        rec = OutsideConstraintRecommendation(
            relaxed_constraint=label,
            plan=outcome.plan,
            expected_return_delta=round(d_ret, 6),
            volatility_delta=round(d_vol, 6),
            drawdown_delta=round(d_dd, 6),
            passed_safety_guard=True,
            explanation=_explain(label, d_ret, d_vol, d_dd),
            profile_update={k: (v.value if isinstance(v, RiskLevel) else v)
                            for k, v in update.items()},
        )
        if best is None or merit > best[0]:
            best = (merit, rec)

    if best is None:
        return None, ("No single change to your settings would add at least "
                      f"{MIN_RETURN_GAIN:.0%} a year while passing the Safety Guard.")
    return best[1], "One safety-checked alternative is available."


def _explain(label: str, d_ret: float, d_vol: float, d_dd: float) -> str:
    def points(x: float) -> str:
        return f"{x * 100:+.1f} points"

    return (f"Outside your current settings: if you change {label}, the plan's expected "
            f"return changes by {points(d_ret)} a year, volatility by {points(d_vol)} and "
            f"the typical worst drop by {points(d_dd)}. It passed the Safety Guard under "
            "that setting. Nothing changes unless you accept it.")
