"""Turn Analysis Agent numbers into a target portfolio.

Objective from the project plan:

    utility = expected return - lambda * risk

Risk is the yearly variance (annual_volatility squared), the standard
mean-variance choice. lambda comes from the user's risk level.
"""

import math

import pandas as pd

from .schemas import SAVINGS, AssetScore, PortfolioState, RiskLevel, UserProfile


# Same yearly scaling the Analysis Agent uses (risk_metrics.TRADING_DAYS).
# Change this if the Analysis Agent switches to another bar size.
PERIODS_PER_YEAR = 252

# Higher lambda = risk counts more = safer portfolio
RISK_AVERSION = {
    RiskLevel.CONSERVATIVE: 4.0,
    RiskLevel.MODERATE: 2.0,
    RiskLevel.AGGRESSIVE: 1.0,
}

# User-facing category of each asset_type in configs/data_live.json
CATEGORY_OF_ASSET_TYPE = {
    "stock": "stocks",
    "market_etf": "stocks",
    "growth_etf": "stocks",
    "real_estate_etf": "property_funds",
    "commodity_etf": "commodities",
    "savings": "savings",
}

# Columns we need from the Analysis Agent output
REQUIRED_COLUMNS = {
    "symbol",
    "predicted_next_return",
    "annual_volatility",
    "maximum_drawdown",
}

# Ignore trades smaller than this (USD)
MIN_TRADE = 1.0


def risk_label(annual_volatility: float) -> str:
    """Give a simple low / medium / high label for explanations."""

    if annual_volatility < 0.10:
        return "low"
    if annual_volatility < 0.25:
        return "medium"
    return "high"


def is_allowed(asset_type: str, allowed_categories: list[str]) -> bool:
    """Check the asset's category is one the user allows."""

    return CATEGORY_OF_ASSET_TYPE.get(asset_type) in allowed_categories


def score_assets(
    analysis: pd.DataFrame,
    asset_types: dict[str, str],
    risk_level: RiskLevel,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> list[AssetScore]:
    """Score every asset and return them best first."""

    # Check that we have the columns we need
    missing = REQUIRED_COLUMNS - set(analysis.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    lam = RISK_AVERSION[risk_level]
    scores = []

    for row in analysis.to_dict("records"):

        predicted = row["predicted_next_return"]
        volatility = row["annual_volatility"]
        drawdown = row["maximum_drawdown"]

        # Skip rows with missing or broken numbers
        if not all(_is_number(x) for x in (predicted, volatility, drawdown)):
            continue

        # Turn the next-period prediction into a yearly return
        expected = float(predicted) * periods_per_year

        # Score = return minus lambda times risk (variance)
        utility = expected - lam * float(volatility) ** 2

        scores.append(AssetScore(
            symbol=row["symbol"],
            asset_type=asset_types.get(row["symbol"], "unknown"),
            expected_return=expected,
            annual_volatility=float(volatility),
            maximum_drawdown=float(drawdown),
            rmse=_optional_number(row.get("rmse")),
            sentiment_score=_optional_number(row.get("sentiment_score")),
            risk_label=risk_label(float(volatility)),
            utility=utility,
        ))

    # Best score first
    return sorted(scores, key=lambda s: s.utility, reverse=True)


def savings_score(annual_rate: float) -> AssetScore:
    """Savings: known return, no market risk, so utility = the rate."""

    return AssetScore(
        symbol=SAVINGS,
        asset_type="savings",
        expected_return=annual_rate,
        annual_volatility=0.0,
        maximum_drawdown=0.0,
        risk_label="very low",
        utility=annual_rate,
    )


def choose_candidates(
    scores: list[AssetScore],
    profile: UserProfile,
    savings: AssetScore,
) -> tuple[list[AssetScore], dict[str, str]]:
    """Keep assets worth buying; say why the others were skipped."""

    candidates = []
    skipped = {}

    for score in scores:

        # The user does not allow this kind of asset
        if not is_allowed(score.asset_type, profile.allowed_categories):
            skipped[score.symbol] = (
                f"{score.asset_type} is not in your allowed asset types"
            )

        # After risk, it does not beat the safe savings rate
        elif score.utility <= savings.utility:
            skipped[score.symbol] = (
                "its return after risk does not beat savings"
            )

        else:
            candidates.append(score)

    # Savings always ranks last because candidates beat it
    if "savings" in profile.allowed_categories:
        candidates.append(savings)

    return candidates, skipped


def allocate(
    candidates: list[AssetScore],
    profile: UserProfile,
    portfolio: PortfolioState,
    frozen: set[str] | None = None,
) -> tuple[dict[str, float], float]:
    """Give each asset a target USD value; return targets and cash left.

    Best assets are filled first, each up to the one-asset share limit.
    Buying or selling a market asset moves at most one transaction's worth
    per round. Savings moves are not market trades, so that limit
    does not apply to them. Frozen symbols (no fresh analysis) are kept
    exactly as they are.
    """

    frozen = frozen or set()

    total = portfolio.total_value()
    cap = profile.max_asset_share * total
    max_tx = profile.max_per_transaction

    # Current value of everything we hold, savings included
    current = dict(portfolio.holdings)
    current[SAVINGS] = portfolio.savings

    # 1. The least each holding must keep this round
    floors = {}

    for symbol, value in current.items():
        if symbol in frozen:
            floors[symbol] = value  # no data: do not touch it
        elif symbol == SAVINGS:
            floors[symbol] = 0.0  # savings can be moved freely
        else:
            floors[symbol] = max(0.0, value - max_tx)  # sell at most one transaction

    budget = total - sum(floors.values())
    targets = dict(floors)

    # 2. Fill the best assets first
    for score in candidates:

        held = current.get(score.symbol, 0.0)
        base = floors.get(score.symbol, 0.0)

        # Highest value allowed: share limit, and one transaction more than now
        upper = cap if score.symbol == SAVINGS else min(cap, held + max_tx)

        extra = min(max(upper - base, 0.0), budget)

        targets[score.symbol] = base + extra
        budget -= extra

    return targets, budget


def _is_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _optional_number(value) -> float | None:
    return float(value) if _is_number(value) else None
