"""Test turning the user's goal text into settings."""

import pytest

from wealth_investor.agents.decision_agent import RiskLevel, parse_goal


def test_growth_with_loss_limit_is_moderate():

    profile = parse_goal("I want growth but can't lose more than 10%", 100_000)

    assert profile.risk_level == RiskLevel.MODERATE
    assert profile.stop_loss == pytest.approx(0.10)


def test_safety_words_mean_conservative():

    profile = parse_goal("Please keep my money safe", 50_000)

    assert profile.risk_level == RiskLevel.CONSERVATIVE


def test_numbers_in_the_goal_override_defaults():

    profile = parse_goal(
        "Aggressive growth please, max $5,000 per trade, "
        "no more than 30% in one asset",
        100_000,
    )

    assert profile.risk_level == RiskLevel.AGGRESSIVE
    assert profile.max_per_transaction == pytest.approx(5_000)
    assert profile.max_asset_share == pytest.approx(0.30)


def test_defaults_when_goal_says_nothing():

    profile = parse_goal("", 100_000)

    assert profile.risk_level == RiskLevel.MODERATE
    assert profile.max_per_transaction == pytest.approx(20_000)
    assert profile.max_asset_share == pytest.approx(0.40)


def test_valid_llm_answer_is_used():

    def fake_llm(prompt):
        return 'Sure: {"risk_level": "aggressive", "stop_loss": 0.2}'

    profile = parse_goal("some goal", 100_000, llm=fake_llm)

    assert profile.risk_level == RiskLevel.AGGRESSIVE
    assert profile.stop_loss == pytest.approx(0.20)


@pytest.mark.parametrize("answer", [
    "not json at all",
    '{"max_asset_share": 1.5}',  # out of range, Pydantic rejects it
])
def test_bad_llm_answer_falls_back_to_rules(answer):

    profile = parse_goal("keep it safe", 100_000, llm=lambda prompt: answer)

    assert profile.risk_level == RiskLevel.CONSERVATIVE
    assert profile.max_asset_share == pytest.approx(0.30)


def test_llm_error_falls_back_to_rules():

    def broken_llm(prompt):
        raise ConnectionError("no internet")

    profile = parse_goal("keep it safe", 100_000, llm=broken_llm)

    assert profile.risk_level == RiskLevel.CONSERVATIVE
