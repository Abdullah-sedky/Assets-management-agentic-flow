"""Approve or block a proposed trade. Never place one.

The Decision Agent proposes a plan. This agent checks each action against
the user's rules and either lets it through or sends back a RevisionRequest.
It does not change amounts. revise_action on the Decision Agent does that,
and it only shrinks or drops, so the loop between the two agents ends.

Rule order for one action, first failure wins:

1. STOP_LOSS_HALT — trading is already halted, or value has fallen from the
   peak by at least the user's stop-loss. Cannot be fixed by a smaller trade.
2. ASSET_NOT_ALLOWED — a buy or a move into savings of a category the user
   did not allow. Selling an existing holding is still allowed, so a
   disallowed asset can be exited. Cannot be fixed by a smaller trade.
3. TRANSACTION_LIMIT — a market buy or sell larger than max_per_transaction.
   Savings deposits and withdrawals are not market trades.
4. ASSET_SHARE_LIMIT — a buy or savings deposit that would leave one symbol
   above max_asset_share of the portfolio.
5. INSUFFICIENT_BALANCE — spending more cash than is available, or selling
   more of a symbol than the portfolio holds.

What the caller (the pipeline) must supply:

- peak_value: the portfolio's highest value so far, in USD. Without it the
  guard cannot see a drawdown and only honours portfolio.trading_halted.
- asset_types: symbol -> asset_type, from configs/data_live.json.

While trading is halted every buy, sell and savings move is blocked, so the
user cannot sell during a halt either. Only NO_ACTION passes.

A malformed action (for example BUY with symbol SAVINGS) is a bug in the
caller, not a broken user rule, so it raises ValueError instead of returning
a RevisionRequest.
"""

from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, Field

from wealth_investor.agents.decision_agent.allocation import CATEGORY_OF_ASSET_TYPE
from wealth_investor.agents.decision_agent.schemas import (
    SAVINGS,
    ActionType,
    DecisionPlan,
    PortfolioState,
    ProposedAction,
    RevisionRequest,
    RuleCode,
    UserProfile,
)


# Same dollar slack the Decision Agent tests use when comparing money.
TOLERANCE = 0.01

# Market trades. Savings moves are not limited by max_per_transaction.
MARKET_ACTIONS = (ActionType.BUY, ActionType.SELL)


class GuardStatus(str, Enum):
    """Overall result of reviewing a plan."""

    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"
    HALTED = "HALTED"


class GuardReport(BaseModel):
    """Result of checking a whole DecisionPlan, in order.

    portfolio_at_block is the portfolio after the approved actions and just
    before the blocked one. Pass it to revise_action so the revised amount is
    based on the real cash and holdings at that point in the plan.
    """

    status: GuardStatus
    trading_halted: bool = False
    request: RevisionRequest | None = None
    message: str = ""
    approved_actions: list[ProposedAction] = Field(default_factory=list)
    portfolio_at_block: PortfolioState | None = None


@dataclass
class _Books:
    """Cash and holdings while walking a plan. Trades do not change total value."""

    cash: float
    savings: float
    holdings: dict[str, float] = field(default_factory=dict)
    trading_halted: bool = False

    @classmethod
    def from_portfolio(cls, portfolio: PortfolioState) -> "_Books":
        return cls(
            cash=portfolio.cash,
            savings=portfolio.savings,
            holdings=dict(portfolio.holdings),
            trading_halted=portfolio.trading_halted,
        )

    def as_state(self) -> PortfolioState:
        return PortfolioState(
            cash=self.cash,
            savings=self.savings,
            holdings=dict(self.holdings),
            trading_halted=self.trading_halted,
        )

    def position(self, symbol: str | None) -> float:
        if symbol == SAVINGS:
            return self.savings
        if not symbol:
            return 0.0
        return self.holdings.get(symbol, 0.0)

    def apply(self, action: ProposedAction) -> None:
        symbol = action.symbol or ""
        amount = action.amount
        if action.action == ActionType.BUY:
            self.cash -= amount
            self.holdings[symbol] = self.position(symbol) + amount
        elif action.action == ActionType.SELL and symbol == SAVINGS:
            self.savings -= amount
            self.cash += amount
        elif action.action == ActionType.SELL:
            self.holdings[symbol] = self.position(symbol) - amount
            self.cash += amount
        elif action.action == ActionType.MOVE_TO_SAVINGS:
            self.cash -= amount
            self.savings += amount


def stop_loss_triggered(
    portfolio: PortfolioState,
    profile: UserProfile,
    peak_value: float | None = None,
) -> bool:
    """True when trading must stop.

    peak_value is the portfolio's high-water mark in USD. Omit it when the
    caller only knows the halted flag and not the peak.
    """

    if portfolio.trading_halted:
        return True
    if peak_value is None or peak_value <= 0:
        return False
    drawdown = (peak_value - portfolio.total_value()) / peak_value
    return drawdown >= profile.stop_loss


def check_action(
    action: ProposedAction,
    profile: UserProfile,
    portfolio: PortfolioState,
    asset_types: dict[str, str],
    peak_value: float | None = None,
) -> RevisionRequest | None:
    """Return a block for this action, or None when it is allowed."""

    if action.action == ActionType.NO_ACTION:
        return None

    _validate_shape(action)

    if stop_loss_triggered(portfolio, profile, peak_value):
        return _block(
            action,
            RuleCode.STOP_LOSS_HALT,
            _halt_message(portfolio, profile, peak_value),
        )

    if action.action in (ActionType.BUY, ActionType.MOVE_TO_SAVINGS):
        category = _category(action.symbol, asset_types)
        if category not in profile.allowed_categories:
            name = action.symbol or "this asset"
            return _block(
                action,
                RuleCode.ASSET_NOT_ALLOWED,
                f"{name} is not in the allowed categories {profile.allowed_categories}.",
            )

    if (
        action.symbol != SAVINGS
        and action.action in MARKET_ACTIONS
        and action.amount > profile.max_per_transaction + TOLERANCE
    ):
        return _block(
            action,
            RuleCode.TRANSACTION_LIMIT,
            (
                f"{_money(action.amount)} is over the "
                f"{_money(profile.max_per_transaction)} per-transaction limit."
            ),
            profile.max_per_transaction,
        )

    if action.action in (ActionType.BUY, ActionType.MOVE_TO_SAVINGS):
        cap = profile.max_asset_share * portfolio.total_value()
        held = portfolio.savings if action.symbol == SAVINGS else portfolio.holdings.get(
            action.symbol or "", 0.0
        )
        if held + action.amount > cap + TOLERANCE:
            room = max(cap - held, 0.0)
            return _block(
                action,
                RuleCode.ASSET_SHARE_LIMIT,
                (
                    f"{action.symbol} would exceed the "
                    f"{profile.max_asset_share:.0%} one-asset limit of {_money(cap)}."
                ),
                room,
            )

    available = _available(action, portfolio)
    if available is not None and action.amount > available + TOLERANCE:
        return _block(
            action,
            RuleCode.INSUFFICIENT_BALANCE,
            _balance_message(action, available),
            max(available, 0.0),
        )

    return None


def review_plan(
    plan: DecisionPlan,
    profile: UserProfile,
    portfolio: PortfolioState,
    asset_types: dict[str, str],
    peak_value: float | None = None,
) -> GuardReport:
    """Check actions in order. Stop at the first one that breaks a rule.

    Approved actions before the block are applied to a temporary copy of the
    portfolio, so a sale can fund a later buy. The caller's portfolio is not
    changed.
    """

    halted = stop_loss_triggered(portfolio, profile, peak_value)
    books = _Books.from_portfolio(portfolio)
    if halted:
        books.trading_halted = True

    approved: list[ProposedAction] = []
    for action in plan.actions:
        request = check_action(
            action,
            profile,
            books.as_state(),
            asset_types,
            peak_value if halted else None,
        )
        if request is not None:
            status = (
                GuardStatus.HALTED
                if request.rule == RuleCode.STOP_LOSS_HALT
                else GuardStatus.BLOCKED
            )
            return GuardReport(
                status=status,
                trading_halted=halted,
                request=request,
                message=request.message,
                approved_actions=approved,
                portfolio_at_block=books.as_state(),
            )
        if action.action != ActionType.NO_ACTION:
            books.apply(action)
            approved.append(action)

    if halted:
        message = _halt_message(portfolio, profile, peak_value)
    elif approved:
        message = f"Approved {len(approved)} action(s)."
    else:
        message = "No trades to check."

    return GuardReport(
        status=GuardStatus.APPROVED,
        trading_halted=halted,
        message=message,
        approved_actions=approved,
    )


def _validate_shape(action: ProposedAction) -> None:
    """Reject actions whose action type and symbol do not belong together."""

    if not action.symbol:
        raise ValueError(f"{action.action.value} needs a symbol.")
    if action.action == ActionType.MOVE_TO_SAVINGS and action.symbol != SAVINGS:
        raise ValueError(
            f"MOVE_TO_SAVINGS must use the symbol {SAVINGS}, got {action.symbol}."
        )
    if action.action == ActionType.BUY and action.symbol == SAVINGS:
        raise ValueError(
            f"BUY cannot target {SAVINGS}; use MOVE_TO_SAVINGS to deposit."
        )


def _category(symbol: str | None, asset_types: dict[str, str]) -> str | None:
    if symbol == SAVINGS:
        return "savings"
    asset_type = asset_types.get(symbol or "")
    if asset_type is None:
        return None
    return CATEGORY_OF_ASSET_TYPE.get(asset_type)


def _available(action: ProposedAction, portfolio: PortfolioState) -> float | None:
    """Cash or shares this action can use. None when the action does not spend a balance."""

    if action.action in (ActionType.BUY, ActionType.MOVE_TO_SAVINGS):
        return portfolio.cash
    if action.action == ActionType.SELL and action.symbol == SAVINGS:
        return portfolio.savings
    if action.action == ActionType.SELL:
        return portfolio.holdings.get(action.symbol or "", 0.0)
    return None


def _balance_message(action: ProposedAction, available: float) -> str:
    if action.action == ActionType.SELL:
        return (
            f"Cannot sell {_money(action.amount)} of {action.symbol}; "
            f"only {_money(available)} is held."
        )
    return (
        f"Cannot spend {_money(action.amount)}; "
        f"only {_money(available)} cash is available."
    )


def _halt_message(
    portfolio: PortfolioState,
    profile: UserProfile,
    peak_value: float | None,
) -> str:
    if peak_value is not None and peak_value > 0:
        drawdown = (peak_value - portfolio.total_value()) / peak_value
        if drawdown >= profile.stop_loss:
            return (
                f"Portfolio is down {drawdown:.1%} from its peak of {_money(peak_value)}, "
                f"past the {profile.stop_loss:.0%} stop-loss. Trading is halted."
            )
    return "Trading is halted by the stop-loss. Waiting for the user."


def _block(
    action: ProposedAction,
    rule: RuleCode,
    message: str,
    max_allowed_amount: float | None = None,
) -> RevisionRequest:
    return RevisionRequest(
        action=action,
        rule=rule,
        message=message,
        max_allowed_amount=max_allowed_amount,
    )


def _money(amount: float) -> str:
    return f"${amount:,.2f}"
