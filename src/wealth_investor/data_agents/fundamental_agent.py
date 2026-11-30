"""Fundamental data agent (reactive): daily P/E and dividend yield per symbol.

Source: yfinance Ticker(...).info (free, unofficial; fetched at most daily and
cached in SQLite). Checked on yfinance 0.2.66 (Nov 2026):
  - `dividendYield` is a PERCENT (1.0 = 1%); `yield` (ETFs) and
    `trailingAnnualDividendYield` are fractions. Everything is stored as a fraction.
  - GLD has no P/E and reports yield 0 -> stored as None ("no data").
The savings-rate job stays in the existing Data Agent, which already runs it.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Callable

from wealth_investor.common.config import DATABASE_PATH, FUNDAMENTALS_REFRESH_HOURS, SYMBOLS

from . import store

InfoFetcher = Callable[[str], dict]


def yfinance_info(symbol: str) -> dict:
    import yfinance as yf

    return yf.Ticker(symbol).info


def _positive(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def parse_info(symbol: str, info: dict) -> dict:
    """Normalise one .info dict into the fundamentals row."""

    trailing_pe = _positive(info.get("trailingPE"))
    forward_pe = _positive(info.get("forwardPE"))

    if _positive(info.get("yield")) is not None:
        dividend = _positive(info.get("yield"))
    elif _positive(info.get("dividendYield")) is not None:
        dividend = _positive(info.get("dividendYield")) / 100.0
    else:
        dividend = _positive(info.get("trailingAnnualDividendYield"))

    return {
        "symbol": symbol,
        "quote_type": info.get("quoteType"),
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "dividend_yield": round(dividend, 6) if dividend is not None else None,
    }


def collect_once(symbols: list[str] = SYMBOLS, fetch: InfoFetcher = yfinance_info,
                 db_path: Path = DATABASE_PATH) -> dict[str, str]:
    """Fetch and store every symbol; one failure never stops the others."""

    errors: dict[str, str] = {}
    fetched_at = store.utc_now()
    rows = []
    for symbol in symbols:
        try:
            info = fetch(symbol)
            row = parse_info(symbol, info)
            keep = {k: info.get(k) for k in ("quoteType", "trailingPE", "forwardPE",
                                             "dividendYield", "yield",
                                             "trailingAnnualDividendYield")}
            rows.append((row["symbol"], fetched_at, row["quote_type"], row["trailing_pe"],
                         row["forward_pe"], row["dividend_yield"], json.dumps(keep)))
        except Exception as error:
            errors[symbol] = f"{type(error).__name__}: {error}"

    with store.connect(db_path) as conn:
        conn.executemany("INSERT OR REPLACE INTO fundamentals VALUES (?, ?, ?, ?, ?, ?, ?)", rows)

    status = "ok" if rows else "error"
    store.heartbeat("fundamental", status,
                    f"{len(rows)} stored; errors: {errors}" if errors else f"{len(rows)} stored",
                    db_path)
    return errors


def run_forever(stop: threading.Event, db_path: Path = DATABASE_PATH,
                hours: float = FUNDAMENTALS_REFRESH_HOURS) -> None:
    while not stop.is_set():
        try:
            collect_once(db_path=db_path)
        except Exception as error:  # never let this agent take the runner down
            store.heartbeat("fundamental", "error", str(error), db_path)
        stop.wait(hours * 3600)
