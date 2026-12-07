"""Decision <-> Safety Guard negotiation (proposal / objection / concession).

Uses only existing functions: the Safety Guard's review_plan objects with a
rule code, the Decision Agent's revise_action concedes by shrinking or
dropping the blocked action. Each round is recorded for the explanation.

The loop runs until the Safety Guard approves (or halts) the plan. Every
round must change the plan: if revise_action cannot make the blocked action
smaller, that action is dropped. So each round shrinks or drops one action and
the loop always ends. The Safety Guard always gives the final verdict.

The round limit is a safety net, not a normal stop: MAX_REVISION_ROUNDS per
action in the plan (one action needs at most 4 rounds: three shrinks, one drop).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from wealth_investor.agents.decision_agent import (
    ActionType,
    DecisionPlan,
    PortfolioState,
    ProposedAction,
    UserProfile,
    revise_action,
)
from wealth_investor.agents.decision_agent.explanations import explain_dropped
from wealth_investor.agents.safety_guard import GuardReport, GuardStatus, review_plan
from wealth_investor.common.config import MAX_REVISION_ROUNDS
from wealth_investor.common.schemas import RevisionRound


@dataclass
class Negotiation:
    status: str  # APPROVED | BLOCKED | HALTED
    plan: DecisionPlan
    report: GuardReport
    rounds: list[RevisionRound] = field(default_factory=list)

    @property
    def approved_actions(self) -> list:
        return list(self.report.approved_actions) if self.status == "APPROVED" else []


def _label(action) -> str:
    return f"{action.action.value} {action.symbol or ''} ${action.amount:,.2f}".replace("  ", " ")


def round_limit(plan: DecisionPlan) -> int:
    """Safety net: MAX_REVISION_ROUNDS for each action in the plan."""
    return MAX_REVISION_ROUNDS * max(1, len(plan.actions))


def _made_progress(revised: ProposedAction, blocked: ProposedAction) -> bool:
    return revised.action != blocked.action or revised.amount < blocked.amount


def check_plan(
    plan: DecisionPlan, profile: UserProfile, portfolio: PortfolioState,
    asset_types: dict[str, str], peak_value: float | None, rounds: list[RevisionRound],
    max_rounds: int | None = None,
) -> Negotiation:
    max_rounds = round_limit(plan) if max_rounds is None else max_rounds
    report = review_plan(plan, profile, portfolio, asset_types, peak_value)
    status = report.status.value if isinstance(report.status, GuardStatus) else str(report.status)
    if status != "BLOCKED" or len(rounds) >= max_rounds:
        rounds = [*rounds, RevisionRound(round=len(rounds) + 1, status=status)]
    return Negotiation(status, plan, report, rounds)


def revise_blocked_plan(
    outcome: Negotiation, profile: UserProfile, portfolio: PortfolioState,
) -> Negotiation:
    request = outcome.report.request
    blocked = request.action
    revised = revise_action(request, profile, outcome.report.portfolio_at_block or portfolio)
    if not _made_progress(revised, blocked):
        # The Decision Agent could not make it smaller: drop it so the loop moves on.
        revised = ProposedAction(action=ActionType.NO_ACTION, symbol=blocked.symbol, amount=0.0,
                                 reason=explain_dropped(blocked, request.message))
    rounds = [*outcome.rounds, RevisionRound(
        round=len(outcome.rounds) + 1, status=outcome.status, rule=request.rule.value,
        blocked_action=_label(blocked), revision=_label(revised),
    )]
    index = next(i for i, action in enumerate(outcome.plan.actions) if action is blocked)
    actions = list(outcome.plan.actions)
    actions[index] = revised
    plan = outcome.plan.model_copy(update={"actions": actions})
    return Negotiation(outcome.status, plan, outcome.report, rounds)


def can_revise(outcome: Negotiation, max_rounds: int | None = None) -> bool:
    max_rounds = round_limit(outcome.plan) if max_rounds is None else max_rounds
    return outcome.status == "BLOCKED" and len(outcome.rounds) < max_rounds


def negotiate(plan: DecisionPlan, profile: UserProfile, portfolio: PortfolioState,
              asset_types: dict[str, str], peak_value: float | None = None,
              max_rounds: int | None = None) -> Negotiation:
    rounds: list[RevisionRound] = []
    while True:
        outcome = check_plan(plan, profile, portfolio, asset_types, peak_value, rounds, max_rounds)
        if not can_revise(outcome, max_rounds):
            return outcome
        outcome = revise_blocked_plan(outcome, profile, portfolio)
        if outcome.plan is plan:
            return outcome
        plan, rounds = outcome.plan, outcome.rounds