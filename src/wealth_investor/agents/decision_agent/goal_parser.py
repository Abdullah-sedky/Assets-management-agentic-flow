"""Turn the user's plain-language goal into validated settings.

Example: "I want growth but can't lose more than 10%"
      -> risk_level=moderate, stop_loss=0.10

An LLM can be plugged in (any function: prompt -> text). Its answer is
validated with Pydantic; if it fails, the keyword rules below are used.
The LLM only fills in settings. It never decides whether a rule is broken.
"""

import json
import re
from typing import Callable

from pydantic import ValidationError

from .schemas import RiskLevel, UserProfile


# Default limits per risk level, used when the goal does not say
DEFAULT_ASSET_SHARE = {
    RiskLevel.CONSERVATIVE: 0.30,
    RiskLevel.MODERATE: 0.40,
    RiskLevel.AGGRESSIVE: 0.50,
}

DEFAULT_STOP_LOSS = {
    RiskLevel.CONSERVATIVE: 0.05,
    RiskLevel.MODERATE: 0.10,
    RiskLevel.AGGRESSIVE: 0.20,
}

# Default max per transaction = this share of the balance
DEFAULT_TRANSACTION_SHARE = 0.20

GROWTH_WORDS = ("growth", "grow", "high return", "maximize", "maximise", "risky")
SAFETY_WORDS = (
    "safe", "protect", "preserve", "low risk", "can't lose", "cannot lose",
    "don't want to lose", "careful", "stable",
)

STOP_LOSS_PATTERN = re.compile(
    r"(?:lose|loss|losing|fall|drop|down)\D{0,20}?(\d+(?:\.\d+)?)\s*%"
)
TRANSACTION_PATTERN = re.compile(
    r"\$?\s*(\d[\d,]*(?:\.\d+)?)\s*(?:usd|dollars)?\s*"
    r"(?:per|each|a|every)\s+(?:transaction|trade|order|purchase)"
)
ASSET_SHARE_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*%\s*(?:in|of|per|on)\s*"
    r"(?:one|any|a single|each|a|the same)\s*(?:asset|investment|stock|holding)"
)


def parse_goal(
    goal: str,
    balance: float,
    llm: Callable[[str], str] | None = None,
    allowed_categories: list[str] | None = None,
) -> UserProfile:
    """Build a UserProfile from the goal text and balance."""

    # Keyword rules always run, so we have a safe fallback
    profile = _parse_with_rules(goal, balance, allowed_categories)

    if llm is None:
        return profile

    try:
        return _parse_with_llm(goal, profile, llm)
    except (ValueError, ValidationError):
        return profile
    except Exception:
        # Network or API errors: keep the rule-based settings
        return profile


def _parse_with_rules(
    goal: str,
    balance: float,
    allowed_categories: list[str] | None,
) -> UserProfile:
    text = goal.lower()

    risk = _risk_level_from_text(text)

    settings = {
        "balance": balance,
        "risk_level": risk,
        "max_per_transaction": DEFAULT_TRANSACTION_SHARE * balance,
        "max_asset_share": DEFAULT_ASSET_SHARE[risk],
        "stop_loss": DEFAULT_STOP_LOSS[risk],
        "goal": goal,
    }

    if allowed_categories is not None:
        settings["allowed_categories"] = allowed_categories

    # Numbers the user wrote override the defaults
    if match := STOP_LOSS_PATTERN.search(text):
        settings["stop_loss"] = float(match.group(1)) / 100

    if match := TRANSACTION_PATTERN.search(text):
        settings["max_per_transaction"] = float(match.group(1).replace(",", ""))

    if match := ASSET_SHARE_PATTERN.search(text):
        settings["max_asset_share"] = float(match.group(1)) / 100

    return UserProfile(**settings)


def _risk_level_from_text(text: str) -> RiskLevel:
    # The user named a level directly
    for level in RiskLevel:
        if level.value in text:
            return level

    if "balanced" in text:
        return RiskLevel.MODERATE

    wants_growth = any(word in text for word in GROWTH_WORDS)
    wants_safety = any(word in text for word in SAFETY_WORDS)

    # Growth but with a loss limit sits in the middle
    if wants_growth and wants_safety:
        return RiskLevel.MODERATE
    if wants_growth:
        return RiskLevel.AGGRESSIVE
    if wants_safety:
        return RiskLevel.CONSERVATIVE

    return RiskLevel.MODERATE


def _parse_with_llm(
    goal: str,
    fallback: UserProfile,
    llm: Callable[[str], str],
) -> UserProfile:
    prompt = (
        "Convert this investor's goal into JSON with exactly these keys:\n"
        '  "risk_level": "conservative" | "moderate" | "aggressive",\n'
        '  "max_per_transaction": number in USD,\n'
        '  "max_asset_share": decimal between 0 and 1,\n'
        '  "stop_loss": decimal between 0 and 1.\n'
        f"The investor's balance is {fallback.balance} USD. "
        "Leave out keys the goal does not mention. Reply with JSON only.\n\n"
        f"Goal: {goal}"
    )

    answer = llm(prompt)

    # Take the JSON object out of the answer
    start, end = answer.find("{"), answer.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("LLM answer has no JSON object")

    data = json.loads(answer[start:end + 1])

    allowed_keys = {"risk_level", "max_per_transaction", "max_asset_share", "stop_loss"}
    updates = {key: value for key, value in data.items() if key in allowed_keys}

    # Pydantic rejects anything out of range
    return UserProfile.model_validate({**fallback.model_dump(), **updates})
