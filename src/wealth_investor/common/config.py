"""Shared settings for the new modules (debate, judge, LLM, orchestrator).

Change numbers here, not in code. Negotiation settings (DEBATE) are kept
configurable so they can be aligned with the course's negotiation lecture.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATABASE_PATH = REPO_ROOT / "data" / "live" / "market_data.sqlite3"
# User data (accounts, goals, plan history, practice portfolios) lives apart from market data
USERS_DATABASE_PATH = REPO_ROOT / "data" / "users" / "wealthguard_users.sqlite3"

SYMBOLS = ["SPY", "QQQ", "VNQ", "GLD", "AAPL"]

# Bull <-> Bear debate (section 6.1 of the brief)
DEBATE = {
    "rounds": 2,  # one round = one Bull turn + one Bear turn
    "first_speaker": "Bull",
    "max_new_args_per_turn": 2,
    "rebuttal_factor": 0.5,  # a rebutted argument keeps half its weight
    "early_stop": True,  # stop when both sides pass in a row
    # Which opponent argument an attack may target:
    #   "any"       - the strongest one we hold a counter for (fair default)
    #   "strongest" - only the opponent's single strongest (the brief's 6.1 rule)
    "attack_target": "any",
    # The first speaker gets one extra rebut-only turn after the last round, so
    # the other side's final points can be answered (False = the brief's rule)
    "closing_turn": True,
}

# How a debate rating changes the expected return the Decision Agent reads
RATING_MULT = {"Buy": 1.2, "Overweight": 1.1, "Hold": 1.0, "Underweight": 0.8, "Sell": 0.0}
RATING_ORDER = ["Sell", "Underweight", "Hold", "Overweight", "Buy"]

# Decision <-> Safety Guard negotiation
MAX_REVISION_ROUNDS = 5

# Outside-constraint recommendation
MIN_RETURN_GAIN = 0.01  # at least 1 point a year to be worth suggesting
SHARE_CAP_STEP = 0.10  # relax the max-share-per-asset by 10 points

# LLM roles: (provider, model). Model IDs change; keep them only here.
# Checked 29 Nov 2026 against this account's Groq model list (the llama-3.x IDs
# were retired; Gemini's free tier was refused for this account, so Bull and
# Bear use different model families on Groq instead).
LLM_ROLES = {
    "decision": ("groq", "openai/gpt-oss-120b"),
    "bull": ("groq", "openai/gpt-oss-20b"),
    "bear": ("groq", "qwen/qwen3.8-27b"),
}
# Tried in order after the role's own model fails
LLM_FALLBACKS = [
    ("groq", "openai/gpt-oss-120b"),
    ("groq", "openai/gpt-oss-20b"),
    ("gemini", "gemini-2.5-flash"),
]
LLM_TEMPERATURE = 0
LLM_TIMEOUT_SECONDS = 30

# Spending limits. The free-tier keys are shared by every account.
LLM_MAX_OUTPUT_TOKENS = 1500  # per call; reasoning models count their thinking too
LLM_MAX_CALLS_PER_RUN = 100  # provider attempts in one run (a normal run uses ~30)
LLM_MAX_FAILED_CHAINS = 3  # after this many calls where every provider failed, stop trying

# Social sentiment: a score from a handful of posts is trivial to fake
SOCIAL_MIN_LABELLED_POSTS = 10

# Data agent schedules
FUNDAMENTALS_REFRESH_HOURS = 24
SOCIAL_REFRESH_HOURS = 24
NEWS_REFRESH_MINUTES = 15
STALE_AFTER_HOURS = {"technical": 0.5, "fundamental": 48, "social": 48}


def load_env(path: Path = REPO_ROOT / ".env") -> None:
    """Read KEY=value lines from .env into os.environ (never overwrites)."""

    if not path.is_file():
        return

    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")

        if value:
            os.environ.setdefault(key.strip(), value)
