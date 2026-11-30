"""One LLM client for two free providers (Groq and Google Gemini).

Both speak the OpenAI chat format, so the `openai` package talks to both.
Every call tries the role's provider, then the other provider, and raises
LLMUnavailable if both fail; callers then use their template text.
"""

from __future__ import annotations

import os
import re
from typing import Callable

from . import config

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key": "GROQ_API_KEY"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key": "GEMINI_API_KEY"},
}
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMUnavailable(RuntimeError):
    """No provider answered (no key, offline, rate limited...)."""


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
    """The role's provider first, then the other one. Raises LLMUnavailable."""

    first = config.LLM_ROLES[role]
    order = [first] + [c for c in config.LLM_FALLBACKS if c != first]
    errors = []

    for name, model_id in order:
        try:
            return chat_fn(name, model_id, system, user)
        except Exception as error:  # network, rate limit, missing key...
            errors.append(f"{name}: {type(error).__name__}: {error}")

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
