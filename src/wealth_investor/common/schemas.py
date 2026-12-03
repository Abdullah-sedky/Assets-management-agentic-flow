"""Shared contracts for the new modules.

These are new schemas only. The existing ones (DecisionPlan, UserProfile, ...)
are not changed; DecisionOutput wraps the existing DecisionPlan instead.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from wealth_investor.agents.decision_agent import DecisionPlan, UserProfile


class AnalysisResult(BaseModel):
    """One asset's analysis plus fundamentals and sentiment (built by the adapter)."""

    symbol: str
    as_of: str
    best_model: str  # "Linear Regression" | "Random Forest"
    predicted_next_return: float  # daily
    expected_return: float  # yearly = predicted_next_return * 252
    rmse: float = Field(ge=0)
    mae: float = Field(ge=0)
    confidence: float = Field(ge=0, le=1)  # abs(pred) / (abs(pred) + rmse)
    daily_volatility: float = Field(ge=0)
    annual_volatility: float = Field(ge=0)
    max_drawdown: float = Field(ge=0)  # positive fraction: 0.33 = fell 33% from a peak
    news_sentiment: float | None = Field(default=None, ge=-1, le=1)
    news_count: int = Field(default=0, ge=0)
    social_sentiment: float | None = Field(default=None, ge=-1, le=1)
    social_source: str | None = None  # "sentisense" | "stocktwits" | None
    earnings_yield: float | None = None  # 1 / trailing P/E
    dividend_yield: float | None = None  # fraction
    savings_rate: float = Field(ge=0)  # fraction, Banque Misr USD
    last_stored_price: float | None = None
    price_time: str | None = None
    provisional_next_return: float | None = None
    live_status: str | None = None


class Argument(BaseModel):
    id: str  # e.g. "high_volatility"
    side: str  # "Bull" | "Bear"
    claim: str
    weight: float  # current strength after rebuttals
    original_weight: float = 0.0
    rebutted_by: str | None = None


class DebateTurn(BaseModel):
    round: int
    speaker: str  # "Bull" | "Bear"
    move: str  # "attack+propose" | "attack" | "propose" | "pass"
    new_arguments: list[str] = Field(default_factory=list)
    rebutted: str | None = None
    rebutted_with: str | None = None
    text: str  # template or LLM wording
    bull_total: float = 0.0
    bear_total: float = 0.0


class DebateResult(BaseModel):
    symbol: str
    bull_score: float
    bear_score: float
    rating: str  # Buy | Overweight | Hold | Underweight | Sell
    rounds_played: int
    ended_by: str  # "max_rounds" | "both_passed"
    transcript: list[DebateTurn]
    board: list[Argument] = Field(default_factory=list)


class OutsideConstraintRecommendation(BaseModel):
    relaxed_constraint: str  # "risk_level: conservative -> moderate"
    plan: DecisionPlan  # built by the existing allocator, checked by the Safety Guard
    expected_return_delta: float
    volatility_delta: float
    drawdown_delta: float
    passed_safety_guard: bool
    explanation: str
    requires_confirmation: bool = True
    profile_update: dict = Field(default_factory=dict)  # fields to change if accepted


class RevisionRound(BaseModel):
    """One Decision <-> Safety Guard exchange."""

    round: int
    status: str  # APPROVED | BLOCKED | HALTED
    rule: str | None = None
    blocked_action: str | None = None
    revision: str | None = None


class DecisionOutput(BaseModel):
    """New wrapper around the existing DecisionPlan."""

    plan: DecisionPlan
    profile: UserProfile | None = None  # the profile this run used
    guard_status: str
    approved_actions: list = Field(default_factory=list)
    ratings: dict[str, str] = Field(default_factory=dict)
    analyses: list[AnalysisResult] = Field(default_factory=list)
    debates: list[DebateResult] = Field(default_factory=list)
    revisions: list[RevisionRound] = Field(default_factory=list)
    recommendation: OutsideConstraintRecommendation | None = None
    recommendation_note: str = ""
    explanation: str = ""
    fact_sheet: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
