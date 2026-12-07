"""Start the three data agents in parallel, all writing to the same SQLite file.

  technical  : the existing live Data Agent, called as is (Finnhub WebSocket
               prices; it also runs its news + VADER and savings-rate jobs)
  fundamental: new, daily yfinance fundamentals
  social     : new, daily SentiSense / StockTwits sentiment
  sync       : fills the gaps since the last run (news, 1-minute bars, daily
               closes, savings-rate history) at start and every 6 hours

Each runs in its own thread; a failing agent logs an error heartbeat and the
others keep going.

    python -m wealth_investor.data_agents.runner          # run until Ctrl+C
    python -m wealth_investor.data_agents.runner --once   # fundamentals + social once
"""

from __future__ import annotations

import argparse
import asyncio
import threading
import time
from pathlib import Path

from wealth_investor.common.config import DATABASE_PATH, load_env

from . import fundamental_agent, social_sentiment, store, sync

SYNC_EVERY_SECONDS = 6 * 3600


def run_gap_sync(db_path: Path = DATABASE_PATH) -> None:
    """Fetch whatever was missed while the PC was off; never stops the other agents."""
    try:
        sync.run_sync(db_path)
    except Exception as error:
        store.heartbeat("sync", "error", f"{type(error).__name__}: {error}", db_path)
        print(f"gap sync failed: {error}")


def run_sync_loop(stop: threading.Event, db_path: Path = DATABASE_PATH) -> None:
    while not stop.wait(SYNC_EVERY_SECONDS):
        run_gap_sync(db_path)


def run_technical(stop: threading.Event, db_path: Path = DATABASE_PATH) -> None:
    """The existing Data Agent, unchanged, in its own event loop."""

    from wealth_investor.agents.data_agent.collect_market_data import DEFAULT_CONFIG, DataAgent

    async def main() -> None:
        stop_async = asyncio.Event()

        async def watch() -> None:
            while not stop.is_set():
                await asyncio.sleep(1)
            stop_async.set()

        watcher = asyncio.create_task(watch())
        try:
            await DataAgent().run(DEFAULT_CONFIG, stop_event=stop_async, db_path=db_path)
        finally:
            watcher.cancel()

    # Heartbeats while it streams, so the orchestrator can spot a dead stream
    def beat() -> None:
        while not stop.wait(300):
            store.heartbeat("technical", "ok", "streaming", db_path)

    store.heartbeat("technical", "ok", "starting", db_path)
    threading.Thread(target=beat, daemon=True).start()
    try:
        asyncio.run(main())
    except Exception as error:
        store.heartbeat("technical", "error", f"{type(error).__name__}: {error}", db_path)
        print(f"technical agent stopped: {error}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the three data agents in parallel")
    parser.add_argument("--once", action="store_true",
                        help="collect fundamentals and social sentiment once, then exit")
    parser.add_argument("--db", type=Path, default=DATABASE_PATH)
    args = parser.parse_args(argv)
    load_env()

    run_gap_sync(args.db)  # catch up on everything missed since the last run

    if args.once:
        print("fundamentals errors:", fundamental_agent.collect_once(db_path=args.db) or "none")
        print("social sources:", social_sentiment.collect_once(db_path=args.db))
        return

    stop = threading.Event()
    agents = {
        "technical": lambda: run_technical(stop, args.db),
        "fundamental": lambda: fundamental_agent.run_forever(stop, args.db),
        "social": lambda: social_sentiment.run_forever(stop, args.db),
        "sync": lambda: run_sync_loop(stop, args.db),
    }
    threads = [threading.Thread(target=fn, name=name, daemon=True) for name, fn in agents.items()]
    for thread in threads:
        thread.start()
    print("Data agents running (Ctrl+C to stop):", ", ".join(agents))
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(1)
    except KeyboardInterrupt:
        stop.set()
        print("Stopping data agents...")
        for thread in threads:
            thread.join(timeout=10)


if __name__ == "__main__":
    main()
