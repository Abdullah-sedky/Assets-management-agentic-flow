"""The block-to-revise loop between the Decision Agent and the Safety Guard.

1. The Safety Guard checks the whole plan.
2. If it blocks an action, the Decision Agent shrinks or drops that action.
3. The Safety Guard checks the revised plan again.

The loop ends when the plan is approved or trading is halted.
"""

from dataclasses import dataclass

from wealth_investor.agents.decision_agent import (
    DecisionPlan,
    PortfolioState,
    UserProfile,
    revise_action,
)
from wealth_investor.agents.safety_guard import GuardReport, GuardStatus, review_plan


# Safety net: each round shrinks or drops one action, so a plan with N
# actions needs at most N rounds. This stops a bug from looping forever.
MAX_ROUNDS = 20


@dataclass(frozen=True)
class LoopResult:
    """The last Safety Guard report, the plan it checked, and the rounds used."""

    report: GuardReport
    plan: DecisionPlan
    rounds: int


def run_guarded_loop(
    plan: DecisionPlan,
    profile: UserProfile,
    portfolio: PortfolioState,
    asset_types: dict[str, str],
    peak_value: float | None = None,
    max_rounds: int = MAX_ROUNDS,
) -> LoopResult:
    """Check the plan, fix blocked actions, and check again."""

    for rounds in range(1, max_rounds + 1):
        report = review_plan(plan, profile, portfolio, asset_types, peak_value)

        # Approved: done. Halted: no smaller amount can fix it, stop and wait.
        if report.status != GuardStatus.BLOCKED:
            return LoopResult(report=report, plan=plan, rounds=rounds)

        blocked = report.request.action

        # report.portfolio_at_block has the cash left after earlier approved
        # actions, so the revision sees the real numbers at that point.
        revised = revise_action(report.request, profile, report.portfolio_at_block)

        if revised == blocked:
            raise RuntimeError(
                f"Revising {blocked.action.value} {blocked.symbol} changed nothing; "
                "the loop would never end."
            )

        # Swap only the blocked action (the same object, not a look-alike)
        actions = [revised if action is blocked else action for action in plan.actions]
        plan = plan.model_copy(update={"actions": actions})

    raise RuntimeError(f"The plan was still blocked after {max_rounds} rounds.")
