"""The Decision <-> Safety Guard loop runs until the Safety Guard is satisfied."""

import wealth_investor.agents.decision_agent_ext.guard_loop as gl
from wealth_investor.agents.decision_agent import (
    ActionType, DecisionPlan, PortfolioState, ProposedAction, UserProfile,
)
from wealth_investor.pipeline import workflow_graph

PROFILE = UserProfile(balance=10_000, max_per_transaction=2_000, max_asset_share=0.30,
                      stop_loss=0.10, allowed_categories=["stocks", "savings"])
PORTFOLIO = PortfolioState(cash=10_000)
TYPES = {"AAPL": "stock", "SPY": "etf", "GLD": "commodity", "VNQ": "reit",
         "QQQ": "etf", "IWM": "etf", "EFA": "etf"}


def plan(*actions):
    return DecisionPlan(status="PROPOSED", risk_level=PROFILE.risk_level, risk_aversion=3.0,
                        actions=[ProposedAction(action=a, symbol=s, amount=x, reason="t")
                                 for a, s, x in actions])


def test_more_problems_than_five_rounds_still_ends_approved():
    p = plan(*[(ActionType.BUY, s, 3_000) for s in TYPES])  # 7 faulty buys
    outcome = gl.negotiate(p, PROFILE, PORTFOLIO, TYPES, 10_000)
    assert outcome.status == "APPROVED"
    assert len(outcome.rounds) > 5


def test_unfixable_action_is_dropped_and_safety_guard_decides(monkeypatch):
    monkeypatch.setattr(gl, "revise_action", lambda req, prof, port: req.action)
    outcome = gl.negotiate(plan((ActionType.BUY, "AAPL", 5_000)), PROFILE, PORTFOLIO, TYPES, 10_000)
    assert outcome.status == "APPROVED"
    assert outcome.plan.actions[0].action == ActionType.NO_ACTION
    assert outcome.rounds[-1].status == "APPROVED"  # last word is the Safety Guard's


def test_every_revision_changes_the_plan(monkeypatch):
    monkeypatch.setattr(gl, "revise_action", lambda req, prof, port: req.action)
    p = plan((ActionType.BUY, "AAPL", 5_000))
    blocked = gl.check_plan(p, PROFILE, PORTFOLIO, TYPES, 10_000, [])
    assert blocked.status == "BLOCKED"
    assert gl.revise_blocked_plan(blocked, PROFILE, PORTFOLIO).plan is not p


def test_halt_still_ends_the_loop_at_once():
    halted = PORTFOLIO.model_copy(update={"trading_halted": True})
    outcome = gl.negotiate(plan((ActionType.BUY, "AAPL", 500)), PROFILE, halted, TYPES, 10_000)
    assert outcome.status == "HALTED" and outcome.approved_actions == []


def test_graph_has_no_decision_to_output_shortcut():
    assert not hasattr(workflow_graph, "_after_decision")