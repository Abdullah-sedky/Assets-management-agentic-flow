"""The Decision Agent's language skills: understand, explain, converse (5c).

Numbers always come from Python. The LLM only reads a JSON fact sheet and
writes sentences; any reply containing a number that is not in the fact sheet
is thrown away and the template text is used instead. Every function works
with llm=None (offline tests and --no-llm demos).
"""

from __future__ import annotations

import json
import re
from typing import Callable

from wealth_investor.common import llm_client

LLM = Callable[[str], str]
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

SYSTEM = ("You are the Decision Agent of WealthGuard AI, a student investment advisor. "
          "You explain plans in plain, friendly English to people new to investing. "
          "Use ONLY facts and numbers from the JSON you are given. Never invent or "
          "recompute numbers. You are not a licensed financial advisor.")


class RecordingLLM:
    """Wraps an LLM callable and keeps every prompt and reply for the runs log."""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm
        self.log: list[dict] = []

    def __call__(self, prompt: str) -> str:
        try:
            reply = self.llm(prompt)
        except Exception as error:
            self.log.append({"prompt": prompt, "error": f"{type(error).__name__}: {error}"})
            raise
        self.log.append({"prompt": prompt, "reply": reply})
        return reply


def decision_llm(chat_fn=llm_client.chat) -> RecordingLLM | None:
    """Groq (Gemini fallback) for the Decision Agent, or None if no key is set."""

    if chat_fn is llm_client.chat and not llm_client.available():
        return None
    return RecordingLLM(llm_client.role_callable("decision", SYSTEM, chat_fn))


# ---------------------------------------------------------------- number check

def _norm(number: str) -> str:
    try:
        return f"{float(number.replace(',', '')):g}"
    except ValueError:
        return number


def numbers_in(text: str) -> set[str]:
    return {_norm(n) for n in NUMBER.findall(text)}


def only_known_numbers(text: str, facts: dict) -> bool:
    return numbers_in(text) <= numbers_in(json.dumps(facts, ensure_ascii=False))


# ---------------------------------------------------------------- explain

def template_explanation(facts: dict) -> str:
    lines = [facts.get("summary", "")]

    if facts.get("guard_status") == "HALTED":
        lines.append("Trading is halted by your stop-loss, so no trades are proposed. "
                     "Review your portfolio before resuming.")

    if facts.get("ratings"):
        lines.append("Debate ratings: " + ", ".join(
            f"{s} {r}" for s, r in facts["ratings"].items()) + ". Expected returns below "
            "already include the debate adjustment (Buy and Overweight raise them, "
            "Underweight lowers them, Sell removes the asset).")

    for action in facts.get("actions", []):
        lines.append(f"- {action['reason']}")

    for symbol, why in facts.get("skipped", {}).items():
        lines.append(f"- {symbol} skipped: {why}.")

    revisions = [r for r in facts.get("revisions", []) if r.get("rule")]
    if revisions:
        lines.append("The Safety Guard asked for changes: " + "; ".join(
            f"{r['blocked_action']} broke {r['rule']}, revised to {r['revision']}"
            for r in revisions) + ".")

    lines.append(f"Safety Guard result: {facts.get('guard_status', 'unknown')}.")

    if facts.get("recommendation"):
        lines.append(facts["recommendation"]["explanation"]
                     + " Say \"accept the recommendation\" to re-run with it.")
    elif facts.get("recommendation_note"):
        lines.append(facts["recommendation_note"])

    return "\n".join(line for line in lines if line)


def explain(facts: dict, llm: LLM | None = None) -> str:
    """Plain-language explanation; template if the LLM fails or adds numbers."""

    fallback = template_explanation(facts)
    if llm is None:
        return fallback

    prompt = ("Explain this investment plan to the user in 120-200 words: what to do, why "
              "(mention the debate ratings that mattered), what the Safety Guard changed, and "
              "the outside-constraint recommendation if there is one. Use only numbers that "
              "appear in the JSON, written exactly the same way.\n\nFACTS JSON:\n"
              + json.dumps(facts, ensure_ascii=False))
    try:
        text = llm(prompt).strip()
    except Exception:
        return fallback

    return text if text and only_known_numbers(text, facts) else fallback


# ---------------------------------------------------------------- converse

SYMBOL_WORDS = {
    "GLD": ("gld", "gold"), "VNQ": ("vnq", "real estate", "property", "reit"),
    "SPY": ("spy", "s&p"), "QQQ": ("qqq", "nasdaq"), "AAPL": ("aapl", "apple"),
}
CATEGORY_OF_SYMBOL = {"GLD": "commodities", "VNQ": "property_funds",
                      "SPY": "stocks", "QQQ": "stocks", "AAPL": "stocks"}


def mentioned_symbols(text: str) -> list[str]:
    low = text.lower()
    return [s for s, words in SYMBOL_WORDS.items() if any(w in low for w in words)]


def detect_intent(question: str, facts: dict) -> dict:
    """Map a request to a profile change. Never applied without the user's yes."""

    low = question.lower()
    allowed = list(facts.get("profile", {}).get("allowed_categories", []))

    if re.search(r"\baccept\b|\bapply\b|go with (the|your) recommendation", low) \
            and facts.get("recommendation"):
        rec = facts["recommendation"]
        return {"kind": "accept_recommendation", "profile_update": rec["profile_update"],
                "confirm": f"Re-run the plan with {rec['relaxed_constraint']}?"}

    if re.search(r"\b(exclude|remove|no|without|drop|avoid)\b", low):
        cats = {CATEGORY_OF_SYMBOL[s] for s in mentioned_symbols(low)}
        cats &= set(allowed)
        if cats:
            return {"kind": "update_profile",
                    "profile_update": {"allowed_categories": [c for c in allowed if c not in cats]},
                    "confirm": f"Re-run without {', '.join(sorted(cats))}?"}

    if re.search(r"\b(include|allow|add)\b", low):
        cats = {CATEGORY_OF_SYMBOL[s] for s in mentioned_symbols(low)} - set(allowed)
        if cats:
            return {"kind": "update_profile",
                    "profile_update": {"allowed_categories": allowed + sorted(cats)},
                    "confirm": f"Re-run allowing {', '.join(sorted(cats))}?"}

    levels = ["conservative", "moderate", "aggressive"]
    current = facts.get("profile", {}).get("risk_level")
    if current in levels:
        i = levels.index(current)
        if re.search(r"more risk|riskier|more aggressive", low) and i < 2:
            return {"kind": "update_profile", "profile_update": {"risk_level": levels[i + 1]},
                    "confirm": f"Re-run as {levels[i + 1]}?"}
        if re.search(r"less risk|safer|more conservative|lower risk", low) and i > 0:
            return {"kind": "update_profile", "profile_update": {"risk_level": levels[i - 1]},
                    "confirm": f"Re-run as {levels[i - 1]}?"}

    return {"kind": "question"}


def template_answer(question: str, facts: dict) -> str:
    symbols = mentioned_symbols(question)
    if not symbols:
        return template_explanation(facts)

    parts = []
    for symbol in symbols:
        rating = facts.get("ratings", {}).get(symbol)
        debate = facts.get("debates", {}).get(symbol, {})
        action = next((a for a in facts.get("actions", []) if a.get("symbol") == symbol), None)
        text = f"{symbol}: rated {rating or 'not rated'}"
        if debate:
            text += (f" (Bull {debate['bull_score']} vs Bear {debate['bear_score']}; "
                     f"key points: {debate['deciding']})")
        if action:
            text += f". Plan: {action['reason']}"
        elif symbol in facts.get("skipped", {}):
            text += f". Not bought: {facts['skipped'][symbol]}"
        parts.append(text + ".")
    return "\n".join(parts)


def answer_question(question: str, facts: dict, history: list[dict] | None = None,
                    llm: LLM | None = None) -> tuple[str, dict]:
    """Answer a follow-up. Returns (answer, intent)."""

    intent = detect_intent(question, facts)
    if intent["kind"] != "question":
        return intent["confirm"] + " (yes/no)", intent

    fallback = template_answer(question, facts)
    if llm is None:
        return fallback, intent

    past = "\n".join(f"{h['role']}: {h['text']}" for h in (history or [])[-6:])
    prompt = ("Answer the user's question about their plan in under 120 words, using only "
              "the facts and numbers in the JSON. If the JSON does not answer it, say so."
              f"\n\nFACTS JSON:\n{json.dumps(facts, ensure_ascii=False)}"
              f"\n\nCONVERSATION SO FAR:\n{past}\n\nQUESTION: {question}")
    try:
        text = llm(prompt).strip()
    except Exception:
        return fallback, intent

    return (text if text and only_known_numbers(text, facts) else fallback), intent
