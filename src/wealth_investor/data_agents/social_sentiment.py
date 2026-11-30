"""Social sentiment, the new part of the Sentiment data agent (Phase 3).

1. Primary: SentiSense (free key: 1,000 requests/month, 30/min). The
   `sentiment` metric is the average tone from -1 (bearish) to +1 (bullish):
   GET https://app.sentisense.ai/api/v2/metrics/entity/{SYMBOL}/metric/sentiment
   header X-SentiSense-API-Key. Returns a list of points; the last point's
   `value` is the current reading (missing value = no reading, not zero).
2. Fallback: StockTwits public stream (no key, unofficial). Score =
   (bullish - bearish) / (bullish + bearish) over posts their authors labelled.
3. Nothing available -> no row; the adapter then sets social_sentiment=None.
The existing news + VADER part stays in the existing Data Agent.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Callable

from wealth_investor.common.config import DATABASE_PATH, SOCIAL_REFRESH_HOURS, SYMBOLS, load_env

from . import store

SENTISENSE_URL = "https://app.sentisense.ai/api/v2/metrics/entity/{symbol}/metric/sentiment"
STOCKTWITS_URL = "https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json"
TIMEOUT = 15

HttpGet = Callable[[str, dict], object]  # (url, headers) -> parsed JSON


def http_get_json(url: str, headers: dict) -> object:
    import requests

    response = requests.get(url, headers={"User-Agent": "WealthGuard-student-project",
                                          **headers}, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


# ------------------------------------------------------------- SentiSense

def parse_sentisense(payload: object) -> float | None:
    points = payload if isinstance(payload, list) else (payload or {}).get("data", [])
    for point in reversed(points or []):
        value = point.get("value") if isinstance(point, dict) else None
        if value is not None:
            return max(-1.0, min(1.0, float(value)))
    return None


def sentisense_score(symbol: str, get: HttpGet = http_get_json) -> tuple[float, object] | None:
    key = os.environ.get("SENTISENSE_API_KEY")
    if not key:
        return None
    payload = get(SENTISENSE_URL.format(symbol=symbol), {"X-SentiSense-API-Key": key})
    score = parse_sentisense(payload)
    return None if score is None else (score, payload)


# ------------------------------------------------------------- StockTwits

def parse_stocktwits(payload: dict) -> tuple[float | None, list[tuple]]:
    """Score from author labels, plus the posts to store."""

    posts = []
    bull = bear = 0
    for message in (payload or {}).get("messages", []):
        label = ((message.get("entities") or {}).get("sentiment") or {}).get("basic")
        posts.append((str(message.get("id")), message.get("created_at"),
                      message.get("body", ""), label))
        bull += label == "Bullish"
        bear += label == "Bearish"
    score = (bull - bear) / (bull + bear) if bull + bear else None
    return score, posts


def stocktwits_score(symbol: str, get: HttpGet = http_get_json):
    payload = get(STOCKTWITS_URL.format(symbol=symbol), {})
    score, posts = parse_stocktwits(payload)
    return score, posts


# ------------------------------------------------------------- agent

def collect_once(symbols: list[str] = SYMBOLS, get: HttpGet = http_get_json,
                 db_path: Path = DATABASE_PATH) -> dict[str, str]:
    """Store one score per symbol from the first source that works."""

    load_env()
    sources: dict[str, str] = {}
    fetched_at = store.utc_now()

    with store.connect(db_path) as conn:
        for symbol in symbols:
            try:
                found = sentisense_score(symbol, get)
                if found is not None:
                    conn.execute("INSERT OR REPLACE INTO social_sentiment VALUES (?, ?, ?, ?, ?)",
                                 (symbol, fetched_at, found[0], "sentisense",
                                  json.dumps(found[1])[:20000]))
                    sources[symbol] = "sentisense"
                    continue
            except Exception as error:
                sources[symbol] = f"sentisense failed ({type(error).__name__})"

            try:
                score, posts = stocktwits_score(symbol, get)
                conn.executemany("INSERT OR IGNORE INTO social_posts VALUES (?, ?, ?, ?, ?)",
                                 [(pid, symbol, created, body, label)
                                  for pid, created, body, label in posts])
                if score is not None:
                    conn.execute("INSERT OR REPLACE INTO social_sentiment VALUES (?, ?, ?, ?, ?)",
                                 (symbol, fetched_at, score, "stocktwits", None))
                    sources[symbol] = "stocktwits"
                else:
                    sources[symbol] = "no labelled posts"
            except Exception as error:
                sources.setdefault(symbol, "")
                sources[symbol] = (sources[symbol] + f"; stocktwits failed "
                                   f"({type(error).__name__})").lstrip("; ")

    ok = any(v in ("sentisense", "stocktwits") for v in sources.values())
    store.heartbeat("social", "ok" if ok else "error", json.dumps(sources), db_path)
    return sources


def run_forever(stop: threading.Event, db_path: Path = DATABASE_PATH,
                hours: float = SOCIAL_REFRESH_HOURS) -> None:
    while not stop.is_set():
        try:
            collect_once(db_path=db_path)
        except Exception as error:
            store.heartbeat("social", "error", str(error), db_path)
        stop.wait(hours * 3600)
