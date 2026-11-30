"""Decision <-> Safety Guard negotiation (proposal / objection / concession).

Uses only existing functions: the Safety Guard's review_plan objects with a
rule code, the Decision Agent's revise_action concedes by shrinking or
dropping the blocked action. Each round is recorded for the explanation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from wealth_investor.agents.decision_agent import (
    DecisionPlan,
    PortfolioState,
    UserProfile,
    revise_action,
)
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


def negotiate(plan: DecisionPlan, profile: UserProfile, portfolio: PortfolioState,
              asset_types: dict[str, str], peak_value: float | None = None,
              max_rounds: int = MAX_REVISION_ROUNDS) -> Negotiation:
    rounds: list[RevisionRound] = []
    report = None

    for number in range(1, max_rounds + 1):
        report = review_plan(plan, profile, portfolio, asset_types, peak_value)
        status = report.status.value if isinstance(report.status, GuardStatus) else str(report.status)

        if status != "BLOCKED":
            rounds.append(RevisionRound(round=number, status=status))
            return Negotiation(status, plan, report, rounds)

        blocked = report.request.action
        at_block = report.portfolio_at_block or portfolio
        revised = revise_action(report.request, profile, at_block)
        rounds.append(RevisionRound(
            round=number, status=status, rule=report.request.rule.value,
            blocked_action=_label(blocked), revision=_label(revised),
        ))

        if revised == blocked:  # no concession possible: stop instead of looping
            break

        actions = [revised if a is blocked else a for a in plan.actions]
        plan = plan.model_copy(update={"actions": actions})
    else:
        # Rounds used up: one last check so the caller sees the real status
        report = review_plan(plan, profile, portfolio, asset_types, peak_value)
        status = report.status.value if isinstance(report.status, GuardStatus) else str(report.status)
        rounds.append(RevisionRound(round=max_rounds + 1, status=status))
        return Negotiation(status, plan, report, rounds)

    return Negotiation("BLOCKED", plan, report, rounds)
