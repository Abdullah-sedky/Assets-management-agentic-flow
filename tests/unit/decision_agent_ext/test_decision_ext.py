"""Debate-aware wrapper, Safety Guard negotiation, recommendation, LLM checks."""

import pandas as pd
import pytest

from wealth_investor.agents.analysis_agent.result_adapter import to_results
from wealth_investor.agents.decision_agent import (
    ActionType,
    PortfolioState,
    RiskLevel,
    UserProfile,
    make_decisions,
)
from wealth_investor.agents.decision_agent_ext.debate_aware import (
    SELL_REASON,
    apply_ratings,
    make_debate_aware_decisions,
)
from wealth_investor.agents.decision_agent_ext.guard_loop import negotiate
from wealth_investor.agents.decision_agent_ext.llm import (
    answer_question,
    detect_intent,
    explain,
    template_explanation,
)
from wealth_investor.agents.decision_agent_ext.recommendation import recommend
from wealth_investor.common import llm_client

TYPES = {"SPY": "market_etf", "QQQ": "growth_etf", "VNQ": "real_estate_etf",
         "GLD": "commodity_etf", "AAPL": "stock"}
SAVINGS_RATE = 0.0176


def analysis(**preds):
    base = {"SPY": 0.0005, "QQQ": 0.0006, "VNQ": 0.0001, "GLD": 0.0004, "AAPL": 0.0007}
    base.update(preds)
    vol = {"SPY": 0.15, "QQQ": 0.22, "VNQ": 0.19, "GLD": 0.13, "AAPL": 0.28}
    return pd.DataFrame([{
        "symbol": s, "best_model": "Linear Regression", "predicted_next_return": p,
        "mae": 0.008, "rmse": 0.01, "daily_volatility": vol[s] / 252 ** 0.5,
        "annual_volatility": vol[s], "maximum_drawdown": 0.15,
    } for s, p in base.items()])


def profile(**changes):
    values = dict(balance=100_000, risk_level=RiskLevel.MODERATE, max_per_transaction=20_000,
                  max_asset_share=0.40, stop_loss=0.10)
    values.update(changes)
    return UserProfile(**values)


def decide(ratings, portfolio=None, prof=None, table=None):
    return make_debate_aware_decisions(
        analysis() if table is None else table, ratings, prof or profile(), portfolio,
        asset_types=TYPES, savings_rate=SAVINGS_RATE)


def bought(plan):
    return {a.symbol: a.amount for a in plan.actions if a.action == ActionType.BUY}


# ------------------------------------------------------------ debate-aware

def test_sell_rating_removes_the_asset_and_says_why():
    plan = decide({"QQQ": "Sell"})
    assert "QQQ" not in bought(plan)
    assert plan.skipped["QQQ"] == SELL_REASON


def test_sell_rating_sells_an_existing_holding():
    held = PortfolioState(cash=80_000, holdings={"QQQ": 20_000})
    plan = decide({"QQQ": "Sell"}, portfolio=held)
    sells = [a for a in plan.actions if a.action == ActionType.SELL and a.symbol == "QQQ"]
    assert sells and sells[0].amount == pytest.approx(20_000)


def test_buy_rating_boosts_and_underweight_cuts_the_return():
    table = analysis()
    adjusted = apply_ratings(table, {"SPY": "Buy", "QQQ": "Underweight"}).set_index("symbol")
    assert adjusted.loc["SPY", "predicted_next_return"] == pytest.approx(0.0005 * 1.2)
    assert adjusted.loc["QQQ", "predicted_next_return"] == pytest.approx(0.0006 * 0.8)


def test_buy_rating_never_makes_a_loss_forecast_worse():
    adjusted = apply_ratings(analysis(SPY=-0.001), {"SPY": "Buy"}).set_index("symbol")
    assert adjusted.loc["SPY", "predicted_next_return"] == pytest.approx(-0.001 / 1.2)


def test_existing_decision_agent_input_is_not_mutated():
    table = analysis()
    before = table.copy()
    apply_ratings(table, {"SPY": "Sell", "QQQ": "Buy"})
    pd.testing.assert_frame_equal(table, before)


def test_all_hold_gives_the_same_plan_as_the_existing_agent():
    table = analysis()
    hold = decide({s: "Hold" for s in TYPES})
    plain = make_decisions(table, profile(), asset_types=TYPES, savings_rate=SAVINGS_RATE)
    assert hold.model_dump() == plain.model_dump()


# ------------------------------------------------------------ guard negotiation

def test_negotiation_revises_a_blocked_action_until_approved():
    plan = decide({})
    too_big = plan.actions[0].model_copy(update={"amount": 30_000})
    plan = plan.model_copy(update={"actions": [too_big, *plan.actions[1:]]})

    outcome = negotiate(plan, profile(), PortfolioState(cash=100_000), TYPES)

    assert outcome.status == "APPROVED"
    assert outcome.rounds[0].rule == "TRANSACTION_LIMIT"
    assert all(a.amount <= 20_000 for a in outcome.approved_actions
               if a.action == ActionType.BUY)


def test_negotiation_halts_on_stop_loss():
    plan = decide({})
    fallen = PortfolioState(cash=80_000)
    outcome = negotiate(plan, profile(), fallen, TYPES, peak_value=100_000)
    assert outcome.status == "HALTED"
    assert outcome.approved_actions == []


# ------------------------------------------------------------ recommendation

def test_recommendation_relaxes_one_constraint_and_passes_the_guard():
    table = analysis(GLD=0.0012)  # gold looks great but commodities are excluded
    prof = profile(risk_level=RiskLevel.CONSERVATIVE)
    results = to_results(table, SAVINGS_RATE, db_path="missing.sqlite3")
    base = decide({}, prof=prof, table=table)
    outcome = negotiate(base, prof, PortfolioState(cash=100_000), TYPES)

    rec, note = recommend(table, {}, results, prof, PortfolioState(cash=100_000),
                          outcome.approved_actions, TYPES, SAVINGS_RATE)

    assert rec is not None and rec.passed_safety_guard and rec.requires_confirmation
    assert rec.expected_return_delta >= 0.01
    assert len(rec.profile_update) == 1  # exactly one soft constraint changed


def test_no_recommendation_when_nothing_gains_a_point():
    table = analysis(SPY=-0.001, QQQ=-0.001, VNQ=-0.001, GLD=-0.001, AAPL=-0.001)
    results = to_results(table, SAVINGS_RATE, db_path="missing.sqlite3")
    base = decide({}, table=table)
    outcome = negotiate(base, profile(), PortfolioState(cash=100_000), TYPES)
    rec, note = recommend(table, {}, results, profile(), PortfolioState(cash=100_000),
                          outcome.approved_actions, TYPES, SAVINGS_RATE)
    assert rec is None and "No single change" in note


# ------------------------------------------------------------ LLM

FACTS = {
    "summary": "Invest $40,000.00 in market assets.",
    "profile": {"risk_level": "moderate", "allowed_categories": ["stocks", "savings"]},
    "actions": [{"action": "BUY", "symbol": "SPY", "amount": "$20,000.00",
                 "reason": "Buy $20,000.00 of SPY: expected return 12.6% a year."}],
    "skipped": {"GLD": "commodity_etf is not in your allowed asset types"},
    "ratings": {"SPY": "Buy", "GLD": "Hold"},
    "debates": {"SPY": {"rating": "Buy", "bull_score": 4, "bear_score": 1,
                        "deciding": "forecast positive"}},
    "guard_status": "APPROVED", "revisions": [],
    "recommendation": {"relaxed_constraint": "allow commodities (GLD)",
                       "explanation": "Allow gold for +1.2 points a year.",
                       "profile_update": {"allowed_categories": ["stocks", "savings",
                                                                 "commodities"]}},
    "recommendation_note": "",
}


def test_explanation_keeps_a_faithful_llm_reply():
    reply = "Put $20,000.00 into SPY, which the debate rated Buy, for about 12.6% a year."
    assert explain(FACTS, lambda prompt: reply) == reply


def test_explanation_falls_back_when_the_llm_invents_a_number():
    text = explain(FACTS, lambda prompt: "SPY will make 35% this year!")
    assert text == template_explanation(FACTS)


def test_explanation_falls_back_when_the_llm_fails():
    def broken(prompt):
        raise llm_client.LLMUnavailable("offline")

    assert explain(FACTS, broken) == template_explanation(FACTS)


def test_intents_map_requests_to_profile_changes():
    assert detect_intent("ok, accept the recommendation", FACTS)["kind"] == "accept_recommendation"
    exclude = detect_intent("please exclude apple and stocks", FACTS)
    assert exclude["profile_update"] == {"allowed_categories": ["savings"]}
    assert detect_intent("can I take more risk?", FACTS)["profile_update"] == {
        "risk_level": "aggressive"}
    assert detect_intent("why SPY?", FACTS)["kind"] == "question"


def test_answer_question_works_offline():
    answer, intent = answer_question("why SPY?", FACTS)
    assert "SPY: rated Buy" in answer and intent["kind"] == "question"


def test_llm_client_falls_back_to_other_models_then_the_other_provider():
    calls = []

    def fake_chat(provider, model, system, user):
        calls.append(provider)
        if provider == "groq":
            raise RuntimeError("429 rate limited")
        return "from gemini"

    assert llm_client.chat_with_fallback("bear", "s", "u", fake_chat) == "from gemini"
    assert calls == ["groq", "groq", "groq", "gemini"]


def test_llm_client_raises_when_both_providers_fail():
    def down(*args):
        raise RuntimeError("offline")

    with pytest.raises(llm_client.LLMUnavailable):
        llm_client.chat_with_fallback("bull", "s", "u", down)
