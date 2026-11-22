"""Decision Agent: turn Analysis Agent results into proposed investments.

Input:  the Analysis Agent table (one row per asset) + the user's profile
Output: a DecisionPlan the Safety Guard checks, one reason per action
"""

import json
import math
from pathlib import Path
from typing import Callable

import pandas as pd

from .allocation import (
    MIN_TRADE,
    PERIODS_PER_YEAR,
    RISK_AVERSION,
    allocate,
    choose_candidates,
    savings_score,
    score_assets,
)
from .explanations import (
    explain_buy,
    explain_dropped,
    explain_revision,
    explain_savings,
    explain_sell,
    money,
    pct,
    polish_reason,
)
from .schemas import (
    SAVINGS,
    ActionType,
    AssetScore,
    DecisionPlan,
    PortfolioState,
    ProposedAction,
    RevisionRequest,
    RuleCode,
    UserProfile,
)


# Repo root: decision_agent -> agents -> wealth_investor -> src -> repo
REPO_ROOT = Path(__file__).resolve().parents[4]
ASSETS_CONFIG = REPO_ROOT / "configs" / "data_live.json"
SAVINGS_CONFIG = REPO_ROOT / "configs" / "bank_savings_rates.json"


def load_asset_types(path: Path = ASSETS_CONFIG) -> dict[str, str]:
    """Read symbol -> asset_type from the Data Agent's config."""

    config = json.loads(Path(path).read_text(encoding="utf-8"))

    return {asset["symbol"]: asset["asset_type"] for asset in config["assets"]}


def load_savings_rate(balance: float, path: Path = SAVINGS_CONFIG) -> float:
    """Pick the yearly savings rate for this balance from the rate tiers.

    Above the top tier we use the top tier's rate (open team decision).
    Below the lowest tier the account cannot be opened, so the rate is 0.
    """

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    tiers = sorted(config["products"], key=lambda p: p["minimum_balance"])

    if not tiers or balance < tiers[0]["minimum_balance"]:
        return 0.0

    for tier in tiers:
        if tier["minimum_balance"] <= balance < tier["maximum_balance"]:
            return float(tier["annual_rate"])

    return float(tiers[-1]["annual_rate"])


def make_decisions(
    analysis: pd.DataFrame,
    profile: UserProfile,
    portfolio: PortfolioState | None = None,
    asset_types: dict[str, str] | None = None,
    savings_rate: float | None = None,
    llm: Callable[[str], str] | None = None,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> DecisionPlan:
    """Propose investments that maximise return - lambda * risk within the limits."""

    # Start from all cash if no portfolio is given
    if portfolio is None:
        portfolio = PortfolioState(cash=profile.balance)

    lam = RISK_AVERSION[profile.risk_level]

    # 1. Situations where we must not trade
    if portfolio.trading_halted:
        return _no_action_plan(
            profile, "Trading is halted by the stop-loss. Waiting for the user."
        )

    if analysis is None or analysis.empty:
        return _no_action_plan(
            profile, "No market analysis available (market closed or not enough data)."
        )

    # 2. Settings from the config files unless given
    if asset_types is None:
        asset_types = load_asset_types()

    if savings_rate is None:
        savings_rate = load_savings_rate(profile.balance)

    # 3. Score every asset: expected return - lambda * risk
    try:
        scores = score_assets(analysis, asset_types, profile.risk_level, periods_per_year)
    except ValueError as error:
        return _no_action_plan(profile, f"Analysis table is not usable: {error}")

    if not scores:
        return _no_action_plan(profile, "No asset has usable analysis numbers.")

    # 4. Keep allowed assets that beat savings, best first
    savings = savings_score(savings_rate)
    candidates, skipped = choose_candidates(scores, profile, savings)

    # Holdings with no fresh analysis are left alone
    scored = {score.symbol for score in scores}
    frozen = {symbol for symbol in portfolio.holdings if symbol not in scored}

    for symbol in frozen:
        skipped[symbol] = "no fresh analysis; holding kept as is"

    # 5. Fill the best assets first, inside the limits
    targets, cash_left = allocate(candidates, profile, portfolio, frozen)

    # 6. Turn target values into buy / sell actions with reasons
    actions = _build_actions(
        targets, candidates, skipped, profile, portfolio, lam, savings_rate, llm
    )

    if not actions:
        return _no_action_plan(
            profile, "The current portfolio already matches the plan.", skipped
        )

    invested = sum(value for symbol, value in targets.items() if symbol != SAVINGS)

    return DecisionPlan(
        status="PROPOSED",
        risk_level=profile.risk_level,
        risk_aversion=lam,
        actions=actions,
        target_values={symbol: round(value, 2) for symbol, value in targets.items()},
        cash_left=round(cash_left, 2),
        skipped=skipped,
        message=(
            f"Invest {money(invested)} in market assets, keep "
            f"{money(targets.get(SAVINGS, 0.0))} in savings and "
            f"{money(cash_left)} as cash."
        ),
    )


def revise_action(
    request: RevisionRequest,
    profile: UserProfile,
    portfolio: PortfolioState,
) -> ProposedAction:
    """Fix an action the Safety Guard blocked.

    The new amount is never bigger than the old one, so the
    Decision Agent <-> Safety Guard loop always ends.
    """

    original = request.action

    # Rules that cannot be fixed by a smaller amount: drop the action
    if request.rule in (RuleCode.ASSET_NOT_ALLOWED, RuleCode.STOP_LOSS_HALT):
        return _dropped(original, request.message)

    # Collect every upper limit that applies, then take the smallest
    limits = [original.amount]

    if request.max_allowed_amount is not None:
        limits.append(request.max_allowed_amount)

    if request.rule == RuleCode.TRANSACTION_LIMIT:
        limits.append(profile.max_per_transaction)

    if request.rule == RuleCode.ASSET_SHARE_LIMIT and original.action == ActionType.BUY:
        cap = profile.max_asset_share * portfolio.total_value()
        held = portfolio.holdings.get(original.symbol, 0.0)
        limits.append(max(cap - held, 0.0))

    if request.rule == RuleCode.INSUFFICIENT_BALANCE and original.action in (
        ActionType.BUY, ActionType.MOVE_TO_SAVINGS
    ):
        limits.append(portfolio.cash)

    new_amount = _round_down(min(limits))

    if new_amount < MIN_TRADE:
        return _dropped(original, request.message)

    return original.model_copy(update={
        "amount": new_amount,
        "reason": explain_revision(original, new_amount, request.message),
    })


def _build_actions(
    targets: dict[str, float],
    candidates: list[AssetScore],
    skipped: dict[str, str],
    profile: UserProfile,
    portfolio: PortfolioState,
    lam: float,
    savings_rate: float,
    llm: Callable[[str], str] | None,
) -> list[ProposedAction]:
    """Compare targets with what we hold and write one action per change."""

    current = dict(portfolio.holdings)
    current[SAVINGS] = portfolio.savings

    cap = profile.max_asset_share * portfolio.total_value()
    score_of = {score.symbol: score for score in candidates}

    sells = []
    buys = []

    for symbol, target in targets.items():

        held = current.get(symbol, 0.0)
        change = target - held

        # Too small to matter
        if abs(change) < MIN_TRADE:
            continue

        # Selling: say why (not allowed, beaten by savings, or over the limit)
        if change < 0:
            amount = _round_down(-change)
            why = skipped.get(symbol) or (
                f"it is above the {pct(profile.max_asset_share)} one-asset limit"
                if held > cap else "money moves to better-scoring assets"
            )
            sells.append(ProposedAction(
                action=ActionType.SELL,
                symbol=symbol,
                amount=amount,
                reason=polish_reason(explain_sell(symbol, amount, why), llm),
            ))
            continue

        # Buying or moving to savings
        amount = _round_down(change)
        score = score_of[symbol]
        limited_by = _limit_reason(symbol, target, change, cap, profile)

        if symbol == SAVINGS:
            action = ActionType.MOVE_TO_SAVINGS
            reason = explain_savings(amount, savings_rate, profile, limited_by)
        else:
            action = ActionType.BUY
            rank = [c.symbol for c in candidates].index(symbol) + 1
            reason = explain_buy(score, amount, rank, lam, profile, limited_by)

        buys.append(ProposedAction(
            action=action,
            symbol=symbol,
            amount=amount,
            reason=polish_reason(reason, llm),
            expected_return=score.expected_return,
            risk_label=score.risk_label,
            utility=score.utility,
        ))

    # Sells first (they free cash), then buys from best to worst
    order = [c.symbol for c in candidates]
    buys.sort(key=lambda a: order.index(a.symbol))

    return sells + buys


def _limit_reason(
    symbol: str,
    target: float,
    change: float,
    cap: float,
    profile: UserProfile,
) -> str | None:
    """Which limit stopped us from putting in more."""

    if target >= cap - 0.01:
        return f"the {pct(profile.max_asset_share)} one-asset limit"

    if symbol != SAVINGS and change >= profile.max_per_transaction - 0.01:
        return f"the {money(profile.max_per_transaction)} per-transaction limit"

    return "the money left to invest"


def _no_action_plan(
    profile: UserProfile,
    message: str,
    skipped: dict[str, str] | None = None,
) -> DecisionPlan:
    return DecisionPlan(
        status="NO_ACTION",
        risk_level=profile.risk_level,
        risk_aversion=RISK_AVERSION[profile.risk_level],
        actions=[ProposedAction(action=ActionType.NO_ACTION, amount=0.0, reason=message)],
        skipped=skipped or {},
        message=message,
    )


def _dropped(original: ProposedAction, message: str) -> ProposedAction:
    return ProposedAction(
        action=ActionType.NO_ACTION,
        symbol=original.symbol,
        amount=0.0,
        reason=explain_dropped(original, message),
    )


def _round_down(amount: float) -> float:
    """Round down to whole cents so we never spend more than we have."""
    return math.floor(amount * 100 + 1e-6) / 100


if __name__ == "__main__":

    # Example Analysis Agent output (same columns as analyze_assets)
    analysis = pd.DataFrame({
        "symbol": ["SPY", "QQQ", "VNQ", "GLD", "AAPL"],
        "best_model": ["Linear Regression"] * 5,
        "predicted_next_return": [0.0004, 0.0006, 0.0002, 0.0005, 0.0008],
        "mae": [0.008, 0.010, 0.009, 0.007, 0.013],
        "rmse": [0.011, 0.013, 0.012, 0.009, 0.017],
        "daily_volatility": [0.010, 0.014, 0.013, 0.009, 0.018],
        "annual_volatility": [0.16, 0.22, 0.20, 0.15, 0.28],
        "maximum_drawdown": [0.10, 0.15, 0.18, 0.08, 0.22],
    })

    # Sara: 100,000 USD, moderate risk, the presentation's rules
    sara = UserProfile(
        balance=100_000,
        risk_level="moderate",
        max_per_transaction=20_000,
        max_asset_share=0.40,
        stop_loss=0.10,
        allowed_categories=["stocks", "property_funds", "savings"],
    )

    plan = make_decisions(analysis, sara)

    print(f"Status: {plan.status}  (lambda = {plan.risk_aversion})")
    print(plan.message)
    print()

    for step in plan.actions:
        print(f"- {step.action.value} {step.symbol} {money(step.amount)}")
        print(f"  {step.reason}")

    print()
    for symbol, why in plan.skipped.items():
        print(f"Skipped {symbol}: {why}")

    # Pretend the Safety Guard blocked the first buy at 8,000
    first_buy = next(a for a in plan.actions if a.action == ActionType.BUY)
    request = RevisionRequest(
        action=first_buy,
        rule=RuleCode.TRANSACTION_LIMIT,
        message="over the per-transaction limit for this test",
        max_allowed_amount=8_000,
    )

    revised = revise_action(request, sara, PortfolioState(cash=sara.balance))

    print()
    print(f"Revised: {revised.action.value} {revised.symbol} {money(revised.amount)}")
    print(f"  {revised.reason}")
