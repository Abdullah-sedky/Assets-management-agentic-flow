"""Bull/Bear negotiation: worked example (brief 6.4), order test, protocol rules."""

import pytest

from wealth_investor.agents.decision_agent_ext.judge import rate, rating_distance
from wealth_investor.common.schemas import AnalysisResult
from wealth_investor.research import run_debate
from wealth_investor.research.prompts import make_wording


def make_result(**overrides):
    pred = 0.14 / 252
    values = dict(
        symbol="QQQ", as_of="2026-11-27", best_model="Linear Regression",
        predicted_next_return=pred, expected_return=0.14,
        rmse=pred * 0.45 / 0.55, mae=0.001, confidence=0.55,
        daily_volatility=0.016, annual_volatility=0.26, max_drawdown=0.33,
        news_sentiment=0.25, news_count=15, social_sentiment=0.40,
        social_source="stocktwits", dividend_yield=0.006, savings_rate=0.045,
    )
    values.update(overrides)
    return AnalysisResult(**values)


BRIEF_RULE = {"attack_target": "strongest", "closing_turn": False}  # the brief's 6.1 protocol


def test_worked_example_two_rounds_is_hold():
    debate = run_debate(make_result(), {"rounds": 2, **BRIEF_RULE})

    assert [(t.bull_total, t.bear_total) for t in debate.transcript] == [
        (3, 0), (2, 4), (4, 4), (4, 5)]
    assert debate.transcript[1].rebutted == "positive_forecast"
    assert debate.transcript[1].rebutted_with == "deep_drawdown"
    assert (debate.bull_score, debate.bear_score, debate.rating) == (4, 5, "Hold")
    assert debate.ended_by == "max_rounds"


def test_worked_example_one_round_is_underweight():
    debate = run_debate(make_result(), {"rounds": 1, **BRIEF_RULE})
    assert (debate.bull_score, debate.bear_score, debate.rating) == (2, 4, "Underweight")


def test_worked_example_under_the_fair_rule_keeps_its_rating():
    # Turn 4: the Bear may now answer "beats savings" with "dividend below savings"
    debate = run_debate(make_result())
    assert debate.transcript[3].rebutted == "beats_savings"
    assert (debate.bull_score, debate.bear_score, debate.rating) == (3.5, 5, "Hold")


def test_the_bull_can_answer_back():
    # Volatile, but its income yield (6%) beats the 4.5% savings rate
    debate = run_debate(make_result(earnings_yield=0.06))
    bull = [(t.rebutted, t.rebutted_with) for t in debate.transcript
            if t.speaker == "Bull" and t.rebutted]
    assert ("high_volatility", "yield_beats_savings") in bull


def test_closing_turn_lets_the_bull_answer_the_bears_last_points():
    # Turn 4: the Bear rebuts "beats savings" with "dividend below savings".
    # Without a closing turn the Bull could never reply; now it answers with its yield.
    result = make_result(earnings_yield=0.06)
    without = run_debate(result, {"closing_turn": False})
    debate = run_debate(result)

    closing = debate.transcript[-1]
    assert len(debate.transcript) == 5 and closing.speaker == "Bull"
    assert (closing.move, closing.new_arguments) == ("attack", [])  # rebut only
    assert (closing.rebutted, closing.rebutted_with) == (
        "dividend_below_savings", "yield_beats_savings")
    assert (without.bull_score, without.bear_score) == (3.5, 4)
    assert (debate.bull_score, debate.bear_score, debate.rating) == (3.5, 3.5, "Hold")
    assert debate.rounds_played == 2


def test_closing_turn_is_a_pass_when_there_is_nothing_to_answer():
    debate = run_debate(make_result())
    assert debate.transcript[-1].move == "pass"
    assert (debate.bull_score, debate.bear_score) == (3.5, 5)


def test_a_conceded_argument_cannot_answer_back():
    # Positive news is knocked down first (the mood disagrees with a negative
    # forecast), so the Bull cannot then use it against "forecast unreliable".
    weak = make_result(expected_return=-0.04, predicted_next_return=-0.04 / 252,
                       rmse=0.01, confidence=0.02, annual_volatility=0.15,
                       max_drawdown=0.1, news_sentiment=0.12, social_sentiment=None,
                       dividend_yield=None, savings_rate=0.018)
    debate = run_debate(weak)
    assert debate.transcript[1].rebutted == "positive_news"
    assert all(t.rebutted_with != "positive_news" for t in debate.transcript)


def test_a_rebutted_argument_cannot_be_used_to_attack():
    # The Bear knocks down "positive forecast" in turn 2, so the Bull cannot then
    # use it to answer "deep drawdown" in turn 3.
    debate = run_debate(make_result())
    assert debate.transcript[1].rebutted == "positive_forecast"
    assert debate.transcript[2].rebutted_with != "positive_forecast"


@pytest.mark.parametrize("overrides", [
    {},
    {"expected_return": -0.05, "predicted_next_return": -0.05 / 252, "news_sentiment": 0.3},
    {"annual_volatility": 0.12, "max_drawdown": 0.08, "confidence": 0.7},
    {"social_sentiment": None, "news_sentiment": None, "dividend_yield": None},
])
def test_speaking_order_changes_rating_by_at_most_one_level(overrides):
    result = make_result(**overrides)
    bull_first = run_debate(result, {"first_speaker": "Bull"}).rating
    bear_first = run_debate(result, {"first_speaker": "Bear"}).rating
    assert rating_distance(bull_first, bear_first) <= 1


def test_debate_stops_early_when_both_pass():
    quiet = make_result(expected_return=0.0, predicted_next_return=0.0, rmse=0.0,
                        confidence=0.4, annual_volatility=0.2, max_drawdown=0.1,
                        news_sentiment=None, social_sentiment=None,
                        dividend_yield=None, savings_rate=0.0)
    debate = run_debate(quiet)
    assert debate.ended_by == "both_passed"
    assert [t.move for t in debate.transcript] == ["pass", "pass"]
    assert debate.rating == "Hold"


def test_an_argument_is_conceded_only_once():
    debate = run_debate(make_result(), {"rounds": 4})
    rebutted = [t.rebutted for t in debate.transcript if t.rebutted]
    assert len(rebutted) == len(set(rebutted))


def test_scores_never_come_from_the_llm_and_bad_wording_falls_back():
    def bull(system, user):
        return "Buy now, it will rise 99% next week!"  # invented number

    def bear(system, user):
        return "Too risky."

    worded = run_debate(make_result(), wording=make_wording(bull, bear))
    plain = run_debate(make_result())

    assert (worded.bull_score, worded.bear_score, worded.rating) == \
        (plain.bull_score, plain.bear_score, plain.rating)
    assert "99%" not in worded.transcript[0].text  # rejected -> template
    assert worded.transcript[1].text == "Bear: Too risky."


@pytest.mark.parametrize("bull,bear,expected", [
    (10, 0, "Buy"), (6, 4, "Overweight"), (5, 5, "Hold"),
    (4, 6, "Underweight"), (0, 3, "Sell"), (0, 0, "Hold"),
])
def test_judge_scale(bull, bear, expected):
    assert rate(bull, bear) == expected
