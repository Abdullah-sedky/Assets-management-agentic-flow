"""One LLM client for two free providers (Groq and Google Gemini).

Both speak the OpenAI chat format, so the `openai` package talks to both.
Every call tries the role's provider, then the other provider, and raises
LLMUnavailable if both fail; callers then use their template text.
"""

from __future__ import annotations

import os
import re
from typing import Callable
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from . import config

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key": "GEMINI_API_KEY"},
}
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMUnavailable(RuntimeError):
    """No provider answered (no key, offline, rate limited...)."""

class LLMBudgetExceeded(LLMUnavailable):
    """Call budget used up, or the providers keep failing.

    Subclass of LLMUnavailable, so every caller that already falls back
    to template text handles it without changes.
    """


class RunBudget:
    """Counts provider attempts for one run and opens a circuit breaker."""

    def __init__(self, max_calls: int = config.LLM_MAX_CALLS_PER_RUN,
                 max_failed_chains: int = config.LLM_MAX_FAILED_CHAINS) -> None:
        self.max_calls = max_calls
        self.max_failed_chains = max_failed_chains
        self.calls = 0
        self.failed_chains = 0
        self._lock = threading.Lock()

    def spend(self) -> None:
        with self._lock:
            if self.failed_chains >= self.max_failed_chains:
                raise LLMBudgetExceeded("providers keep failing; skipping the LLM for this run")
            if self.calls >= self.max_calls:
                raise LLMBudgetExceeded(f"LLM call budget used up ({self.max_calls} calls)")
            self.calls += 1

    def chain_ok(self) -> None:
        with self._lock:
            self.failed_chains = 0

    def chain_failed(self) -> None:
        with self._lock:
            self.failed_chains += 1


_budget: ContextVar[RunBudget | None] = ContextVar("llm_run_budget", default=None)


@contextmanager
def run_budget(max_calls: int = config.LLM_MAX_CALLS_PER_RUN,
               max_failed_chains: int = config.LLM_MAX_FAILED_CHAINS) -> Iterator[RunBudget]:
    """Limit every LLM call made inside the `with` block."""

    budget = RunBudget(max_calls, max_failed_chains)
    token = _budget.set(budget)
    try:
        yield budget
    finally:
        _budget.reset(token)


def chat(provider: str, model: str, system: str, user: str,
         temperature: float = config.LLM_TEMPERATURE) -> str:
    """One chat call to one provider. Raises on any error."""

    from openai import OpenAI  # imported here so offline tests never need it

    settings = PROVIDERS[provider]
    key = os.environ.get(settings["key"])

    if not key:
        raise LLMUnavailable(f"{settings['key']} is not set")

    client = OpenAI(api_key=key, base_url=settings["base_url"],
                    timeout=config.LLM_TIMEOUT_SECONDS, max_retries=1)
    reply = client.chat.completions.create(
        model=model,
        temperature=temperature,
        max_tokens=config.LLM_MAX_OUTPUT_TOKENS,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
    )
    text = reply.choices[0].message.content or ""
    text = THINK.sub("", text)  # reasoning models may include their notes

    if not text.strip():
        raise LLMUnavailable(f"{provider} returned an empty answer")

    return text.strip()


def chat_with_fallback(role: str, system: str, user: str,
                       chat_fn: Callable[..., str] = chat) -> str:
    first = config.LLM_ROLES[role]
    order = [first] + [c for c in config.LLM_FALLBACKS if c != first]
    errors = []
    budget = _budget.get()

    for name, model_id in order:
        if budget is not None:
            budget.spend()  # outside the try: a spent budget must stop the whole chain
        try:
            answer = chat_fn(name, model_id, system, user)
            if budget is not None:
                budget.chain_ok()
            return answer
        except Exception as error:  # network, rate limit, missing key...
            errors.append(f"{name}: {type(error).__name__}: {error}")

    if budget is not None:
        budget.chain_failed()
    raise LLMUnavailable("; ".join(errors))


def role_callable(role: str, system: str = "You are a careful financial assistant.",
                  chat_fn: Callable[..., str] = chat) -> Callable[[str], str]:
    """A prompt -> text function, the shape the existing Decision Agent accepts."""

    def ask(prompt: str) -> str:
        return chat_with_fallback(role, system, prompt, chat_fn)

    return ask


def available() -> bool:
    """True if at least one provider key is set."""

    config.load_env()
    return any(os.environ.get(p["key"]) for p in PROVIDERS.values())
