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
    assert intent["kind"] == "question"
    assert "$20,000.00 into the SPY stock fund" in answer
    assert "could earn about 12.6% a year" in answer
    assert "Bull" not in answer and "forecast positive" not in answer


def test_follow_up_about_the_rest_of_the_money_uses_remaining_cash():
    facts = {**FACTS, "cash_after_plan": "$16,000.00"}
    answer, intent = answer_question("what will u do with the rest of the money", facts)
    assert intent["kind"] == "question"
    assert "$16,000.00 left as cash" in answer


def test_chat_resolves_them_to_leftover_cash_and_explains_why():
    facts = {**FACTS, "actions": [{
        **FACTS["actions"][0],
        "reason": "Amount limited by the $20,000.00 per-transaction limit.",
    }]}
    history = [
        {"role": "user", "text": "what will u do with the rest of the money"},
        {"role": "agent", "text": "You'd have $16,000.00 left as cash."},
    ]
    answer, _ = answer_question("why didnt u invest them", facts, history)
    assert "Your limits capped how much" in answer
    assert "outside the investment types you allowed" in answer


def test_cash_follow_up_works_from_the_opening_plan_and_after_a_failed_reply():
    question = "why didnt u invest them"
    facts = {**FACTS, "summary": "Keep $16,000.00 as cash."}
    unhelpful_reply = "I don't have enough detail to answer that from this plan."
    histories = [[], [{"role": "user", "text": question},
                      {"role": "agent", "text": unhelpful_reply}]]
    for history in histories:
        answer, _ = answer_question(question, facts, history, llm=lambda _: unhelpful_reply)
        assert "The unspent money stays in cash." in answer


def test_chat_explains_why_this_money_stayed_in_cash():
    facts = {**FACTS, "cash_after_plan": "$16,000.00"}
    question = "whats is the money left not invested"
    answer, _ = answer_question(question, facts)
    assert "$16,000.00 left as cash" in answer

    history = [{"role": "user", "text": question}, {"role": "agent", "text": answer}]
    answer, _ = answer_question("why didnt u invest this money", facts, history)
    assert "outside the investment types you allowed" in answer


@pytest.mark.parametrize("question", ["what were these limits", "remind me of the limits",
                                      "constraints?", "recap my caps"])
def test_chat_lists_the_actual_limits_after_explaining_leftover_cash(question):
    facts = {**FACTS, "profile": {
        **FACTS["profile"],
        "max_per_transaction": "$4,000.00",
        "max_asset_share": "20.00%",
        "stop_loss": "8.00%",
    }}
    history = [{"role": "agent", "text": "Your limits capped how much the plan could invest."}]
    answer, intent = answer_question(question, facts, history)
    assert intent["kind"] == "question"
    assert "$4,000.00 per trade" in answer
    assert "20.00% of the portfolio" in answer
    assert "8.00% from its highest value" in answer


def test_open_ended_chat_receives_project_and_saved_account_context():
    facts = {**FACTS, "saved_account": {"plan_counts": {"plans": 3, "applied": 1}}}

    def provider(prompt):
        assert "PROJECT KNOWLEDGE" in prompt and "LangGraph" in prompt
        assert '"plan_counts": {"plans": 3, "applied": 1}' in prompt
        assert "Walk me through how this all fits together" in prompt
        return "The research feeds a plan, then the Safety Guard reviews it."

    answer, _ = answer_question("Walk me through how this all fits together", facts, llm=provider)
    assert answer == "The research feeds a plan, then the Safety Guard reviews it."
    assert "3 saved plans" in answer_question("Show me my plan history", facts)[0]
    assert "LangGraph" in answer_question("How do the agents work together?", facts)[0]


def test_portfolio_overview_works_before_a_practice_portfolio_is_saved():
    facts = {**FACTS, "cash_after_plan": "$5,000.00", "portfolio_before_plan": {
        "total": "$25,000.00", "cash": "$25,000.00", "savings": "$0.00", "holdings": {},
    }}
    answer, _ = answer_question("tell me everything about my portfolio", facts)
    assert "$25,000.00 in cash" in answer
    assert "Starting investments: none" in answer
    assert "$20,000.00 into the SPY stock fund" in answer
    assert "$5,000.00 left as cash" in answer


@pytest.mark.parametrize(("question", "expected"), [
    ("How much money did I start with?", "$25,000.00"),
    ("What risk level did I choose?", "conservative"),
    ("How much can I put into a single trade?", "$4,000.00"),
    ("How much can I put into one investment?", "20.00%"),
    ("What's my stop-loss?", "8.00%"),
    ("What can I invest in?", "stocks and stock funds, bank savings"),
    ("What was my original investment goal?", "I want to grow $25,000 slowly."),
])
def test_chat_answers_questions_about_the_profile_offline(question, expected):
    facts = {**FACTS, "profile": {
        "goal": "I want to grow $25,000 slowly.",
        "balance": "$25,000.00",
        "risk_level": "conservative",
        "max_per_transaction": "$4,000.00",
        "max_asset_share": "20.00%",
        "stop_loss": "8.00%",
        "allowed_categories": ["stocks", "savings"],
    }}
    answer, intent = answer_question(question, facts)
    assert intent["kind"] == "question"
    assert expected in answer


@pytest.mark.parametrize("question", ["Explain it more simply", "in simpler terms"])
def test_simplification_does_not_repeat_the_report(question):
    for llm in (None, lambda prompt: template_explanation(FACTS),
                lambda prompt: "You'll earn 99% this year."):
        answer, intent = answer_question(question, FACTS, llm=llm)
        assert intent["kind"] == "question"
        assert "$20,000.00 into the SPY stock fund" in answer
        assert "could earn about 12.6% a year" in answer
        assert "Its value can fall." in answer


def test_simplification_follows_the_investment_in_the_previous_question():
    facts = {**FACTS, "actions": [{
        "action": "BUY", "symbol": "AAPL", "amount": "$10,000.00",
        "reason": "Buy Apple: worst past drop 33.4%. It beats savings. "
                  "Amount limited by the $10,000.00 per-transaction limit.",
    }, *FACTS["actions"]]}
    history = [{"role": "user", "text": "Why AAPL?"}]
    answer, _ = answer_question("in simpler terms", facts, history)
    assert "could earn more than savings" in answer
    assert "fallen 33.4%" in answer
    assert "limit on any single purchase" in answer
    assert "SPY" not in answer


def test_follow_up_explains_a_term_without_suggesting_a_plan_change():
    answer, intent = answer_question("What does lower volatility mean?", FACTS)
    assert intent["kind"] == "question"
    assert "price tends to swing" in answer
    assert detect_intent("Why didn't you add gold?", FACTS)["kind"] == "question"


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
