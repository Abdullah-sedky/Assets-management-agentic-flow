"""Write a plain-English reason for every proposed action.

Reasons are built from templates, so the numbers always match the math.
An LLM can optionally reword them, but only if it keeps every number.
"""

import re
from typing import Callable

from .schemas import AssetScore, ProposedAction, UserProfile


def money(amount: float) -> str:
    return f"${amount:,.2f}"


def pct(value: float) -> str:
    return f"{value:.1%}"


def explain_buy(
    score: AssetScore,
    amount: float,
    rank: int,
    lam: float,
    profile: UserProfile,
    limited_by: str | None,
) -> str:
    """Why we buy this asset, and why this amount."""

    parts = [
        f"Buy {money(amount)} of {score.symbol}: expected return "
        f"{pct(score.expected_return)} a year with {score.risk_label} risk "
        f"(volatility {pct(score.annual_volatility)}, worst past drop "
        f"{pct(score.maximum_drawdown)}).",
        f"Its score {score.utility:.3f} (return - {lam:g} x risk) ranks "
        f"#{rank} for a {profile.risk_level.value} investor and beats savings.",
    ]

    # Mention the news if the Analysis Agent passed sentiment along
    if score.sentiment_score is not None:
        mood = _sentiment_word(score.sentiment_score)
        parts.append(f"Recent news is {mood} ({score.sentiment_score:+.2f}).")

    if limited_by:
        parts.append(f"Amount limited by {limited_by}.")

    return " ".join(parts)


def explain_savings(
    amount: float,
    rate: float,
    profile: UserProfile,
    limited_by: str | None,
) -> str:
    """Why money goes to the savings account."""

    text = (
        f"Move {money(amount)} to savings at {pct(rate)} a year: no market "
        f"risk, a safe base for a {profile.risk_level.value} investor."
    )

    if limited_by:
        text += f" Amount limited by {limited_by}."

    return text


def explain_sell(symbol: str, amount: float, why: str) -> str:
    """Why we sell (or withdraw from savings)."""

    return f"Sell {money(amount)} of {symbol}: {why}."


def explain_revision(original: ProposedAction, new_amount: float, message: str) -> str:
    """What changed after the Safety Guard blocked an action."""

    return (
        f"Revised from {money(original.amount)} to {money(new_amount)} "
        f"because the Safety Guard said: {message}. "
        f"Original reason: {original.reason}"
    )


def explain_dropped(original: ProposedAction, message: str) -> str:
    """Why a blocked action was dropped completely."""

    return (
        f"Dropped {original.action.value} of {original.symbol} "
        f"({money(original.amount)}) because the Safety Guard said: {message}."
    )


def polish_reason(reason: str, llm: Callable[[str], str] | None) -> str:
    """Let an LLM reword a reason; keep the original if it changes any number."""

    if llm is None:
        return reason

    prompt = (
        "Rewrite this investment explanation in plain, friendly English for "
        "someone new to investing. Keep every number exactly as written. "
        "Reply with the explanation only.\n\n" + reason
    )

    try:
        rewritten = llm(prompt).strip()
    except Exception:
        return reason

    # Every number in the original must still be there
    numbers = re.findall(r"\d[\d,.]*%?", reason)

    if not rewritten or any(n not in rewritten for n in numbers):
        return reason

    return rewritten


def _sentiment_word(score: float) -> str:
    if score >= 0.05:
        return "positive"
    if score <= -0.05:
        return "negative"
    return "neutral"
