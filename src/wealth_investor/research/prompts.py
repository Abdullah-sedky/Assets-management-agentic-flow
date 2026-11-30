"""Optional LLM wording for debate turns.

The prompt structure follows TradingAgents' bull/bear researcher prompts
(TauricResearch, Apache-2.0): role, focus points, resources (analysis JSON,
debate history, opponent's last message), answer the opponent directly.
The LLM only words the move the rule engine already chose; scores never come
from it. Any text that adds a number not in the chosen arguments is rejected.
"""

from __future__ import annotations

import re
from typing import Callable

from wealth_investor.common.schemas import AnalysisResult

MAX_WORDS = 120
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")

ROLE = {
    "Bull": ("You are a Bull researcher arguing FOR investing in {symbol}. Focus on growth, "
             "positive signals and why the risks are acceptable."),
    "Bear": ("You are a Bear researcher arguing AGAINST investing in {symbol}. Focus on risks, "
             "weak signals and why savings may be better."),
}


def build_prompt(speaker: str, move: dict, last_message: str | None,
                 result: AnalysisResult) -> tuple[str, str]:
    system = ROLE[speaker].format(symbol=result.symbol) + (
        f" Write at most {MAX_WORDS} words of conversational argument. Use ONLY the points "
        "listed below and only the numbers in them. Do not add new facts or numbers.")
    points = []
    if move["rebutted"] is not None:
        points.append(f"Rebut the opponent's point \"{move['rebutted'].claim}\" using: "
                      f"{move['rebutted_with'].claim}")
    points += [f"Argue: {a.claim}" for a in move["new"]]
    user = "Your points this turn:\n- " + "\n- ".join(points)
    if last_message:
        user += f"\n\nOpponent's last message (answer it directly):\n{last_message}"
    return system, user


def allowed_numbers(move: dict) -> set[str]:
    texts = [a.claim for a in move["new"]]
    if move["rebutted"] is not None:
        texts += [move["rebutted"].claim, move["rebutted_with"].claim]
    return {_norm(n) for t in texts for n in NUMBER.findall(t)}


def is_faithful(text: str, move: dict) -> bool:
    """Short enough and every number comes from the chosen arguments."""

    if len(text.split()) > MAX_WORDS * 1.2:
        return False
    allowed = allowed_numbers(move)
    return all(_norm(n) in allowed for n in NUMBER.findall(text))


def make_wording(ask_bull: Callable[[str, str], str], ask_bear: Callable[[str, str], str]):
    """Build a debate `wording` function from two (system, user) -> text callables."""

    def wording(speaker, move, board, result):
        system, user = build_prompt(speaker, move, board.last_message(), result)
        ask = ask_bull if speaker == "Bull" else ask_bear
        text = ask(system, user).strip()
        return f"{speaker}: {text}" if is_faithful(text, move) else None

    return wording


def _norm(number: str) -> str:
    try:
        return f"{abs(float(number)):g}"
    except ValueError:
        return number
