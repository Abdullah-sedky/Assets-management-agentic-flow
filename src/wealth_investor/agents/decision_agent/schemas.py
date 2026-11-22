"""Data shapes the Decision Agent reads and returns.

These live inside the Decision Agent folder for now. Once the team agrees
on the shared schemas, they can move to wealth_investor/shared/.
"""

from enum import Enum

from pydantic import BaseModel, Field


# Symbol used for the bank savings account in every table and action
SAVINGS = "SAVINGS"


class RiskLevel(str, Enum):
    """How much risk the user is willing to take."""

    CONSERVATIVE = "conservative"
    MODERATE = "moderate"
    AGGRESSIVE = "aggressive"


class ActionType(str, Enum):
    """What the Decision Agent can propose."""

    BUY = "BUY"
    SELL = "SELL"  # with symbol SAVINGS this means "withdraw from savings"
    MOVE_TO_SAVINGS = "MOVE_TO_SAVINGS"
    NO_ACTION = "NO_ACTION"


class RuleCode(str, Enum):
    """Rules the Safety Guard can say were broken."""

    TRANSACTION_LIMIT = "TRANSACTION_LIMIT"
    ASSET_SHARE_LIMIT = "ASSET_SHARE_LIMIT"
    ASSET_NOT_ALLOWED = "ASSET_NOT_ALLOWED"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    STOP_LOSS_HALT = "STOP_LOSS_HALT"


class UserProfile(BaseModel):
    """The user's money, risk level and safety rules (all amounts in USD)."""

    balance: float = Field(gt=0)
    risk_level: RiskLevel = RiskLevel.MODERATE
    max_per_transaction: float = Field(gt=0)
    max_asset_share: float = Field(gt=0, le=1)  # 0.40 = 40% of the portfolio
    stop_loss: float = Field(gt=0, lt=1)  # 0.10 = halt after a 10% fall
    allowed_categories: list[str] = Field(
        default_factory=lambda: ["stocks", "property_funds", "savings"]
    )
    goal: str = ""


class PortfolioState(BaseModel):
    """What the user owns right now."""

    cash: float = Field(ge=0)
    savings: float = Field(default=0.0, ge=0)
    holdings: dict[str, float] = Field(default_factory=dict)  # symbol -> USD value
    trading_halted: bool = False  # set after the stop-loss triggers

    def total_value(self) -> float:
        """Cash + savings + everything invested."""
        return self.cash + self.savings + sum(self.holdings.values())


class AssetScore(BaseModel):
    """One asset after the Decision Agent scores it."""

    symbol: str
    asset_type: str
    expected_return: float  # yearly, decimal
    annual_volatility: float = Field(ge=0)
    maximum_drawdown: float = Field(ge=0)
    rmse: float | None = None
    sentiment_score: float | None = None  # -1..1, optional
    risk_label: str
    utility: float  # expected_return - lambda * risk


class ProposedAction(BaseModel):
    """One step the Decision Agent wants to take, with its reason."""

    action: ActionType
    symbol: str | None = None
    amount: float = Field(ge=0)
    reason: str
    expected_return: float | None = None
    risk_label: str | None = None
    utility: float | None = None


class DecisionPlan(BaseModel):
    """Everything the Decision Agent hands to the Safety Guard."""

    status: str  # "PROPOSED" or "NO_ACTION"
    risk_level: RiskLevel
    risk_aversion: float  # the lambda used
    actions: list[ProposedAction] = Field(default_factory=list)
    target_values: dict[str, float] = Field(default_factory=dict)
    cash_left: float = 0.0
    skipped: dict[str, str] = Field(default_factory=dict)  # symbol -> why
    message: str = ""


class RevisionRequest(BaseModel):
    """What the Safety Guard sends back when it blocks an action."""

    action: ProposedAction
    rule: RuleCode
    message: str
    max_allowed_amount: float | None = Field(default=None, ge=0)
