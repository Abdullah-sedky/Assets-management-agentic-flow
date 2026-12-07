"""Fill the gaps in market data since the last run (incremental sync).

The live Data Agent only saves what arrives while it is running. When the PC
was off, this module fetches what was missed and stores it in the same tables,
so the history has no holes:

  news           Finnhub company news, up to 365 days back, scored with the
                 same VADER headline sentiment as the live news
  bars_1m        1-minute price bars from Yahoo Finance, up to 29 days back;
                 only minutes with no saved bar (from any source) are added
  daily          completed daily closes from Yahoo Finance; only new days
  savings_rates  every bank rate seen is kept in bank_savings_rate_history
                 (the live table only keeps the current rate)
  cbe_fx         official Central Bank of Egypt exchange rates (buy / sell in
                 EGP) for 9 currencies, from 25 Nov 2014; table cbe_exchange_rates

A bookmark per dataset and symbol (table sync_state) records how far the data
is complete. Each run starts from the bookmark, so a PC that was off for a day
or for weeks catches up in one run. A failed fetch leaves its bookmark where
it was, so the next run retries the same range.

    python -m wealth_investor.data_agents.sync
"""

from __future__ import annotations

import html
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, time as clock_time, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from wealth_investor.common.config import DATABASE_PATH, load_env
from wealth_investor.data_agents import store

NEWS_MAX_DAYS = 365        # Finnhub free plan keeps about one year of company news
NEWS_FIRST_RUN_DAYS = 30   # how far back to start when there is no news at all
NEWS_OVERLAP = timedelta(days=1)  # re-read the last day: late articles, no duplicates
NEWS_CHUNK_DAYS = 7
NEWS_CALL_PAUSE = 1.1      # seconds between Finnhub calls (free plan: 60 a minute)

BARS_MAX_DAYS = 29         # Yahoo keeps 1-minute bars for about 30 days
BARS_FIRST_RUN_DAYS = 7
BARS_CHUNK_DAYS = 7        # Yahoo returns at most about 8 days of 1-minute bars per call
BARS_SETTLE = timedelta(minutes=15)  # leave the newest minutes to the next run
BAR_SECONDS = 60
BAR_SOURCE = "yfinance_backfill"

YAHOO_PAUSE = 0.5          # seconds between Yahoo calls
YAHOO_RETRY_WAIT = 10      # seconds to wait once after a rate-limit answer

CBE_PAGE = "https://www.cbe.org.eg/en/economic-research/statistics/exchange-rates/historical-data"
CBE_API = "https://www.cbe.org.eg/api/statistics/GetHistoricalData"
CBE_CURRENCIES = ["US Dollar", "Euro", "Pound Sterling", "Swiss Franc", "Japanese Yen 100",
                  "Saudi Riyal", "Kuwaiti Dinar", "UAE Dirham", "Chinese yuan"]
CBE_FIRST_DATE = date(2014, 11, 25)   # the CBE page has no older data
CBE_OVERLAP_DAYS = 3                  # re-read the last days: late or corrected rates
CBE_CHUNK_DAYS = 366                  # one request returns a whole year without paging
CBE_PAUSE = 1.0
CBE_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
               "Accept-Language": "en-US,en;q=0.9"}

DAILY_FIRST_DATE = "2023-01-01"   # same start as the Analysis Agent's history
DAILY_OVERLAP_DAYS = 10

SYNC_TABLES = """
CREATE TABLE IF NOT EXISTS sync_state (
    dataset TEXT NOT NULL,
    symbol TEXT NOT NULL,
    synced_until TEXT NOT NULL,
    last_run_at TEXT NOT NULL,
    last_status TEXT NOT NULL,
    rows_added INTEGER NOT NULL,
    PRIMARY KEY (dataset, symbol)
);
CREATE TABLE IF NOT EXISTS cbe_exchange_rates (
    date TEXT NOT NULL,
    currency TEXT NOT NULL,
    buy REAL NOT NULL,
    sell REAL NOT NULL,
    collected_at TEXT NOT NULL,
    PRIMARY KEY (date, currency)
);
CREATE TABLE IF NOT EXISTS bank_savings_rate_history (
    product_key TEXT NOT NULL,
    bank_name TEXT NOT NULL,
    product_name TEXT NOT NULL,
    annual_rate REAL NOT NULL,
    effective_date TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    PRIMARY KEY (product_key, annual_rate, effective_date)
);
"""


@dataclass
class SyncResult:
    dataset: str
    symbol: str
    status: str          # ok | skipped | error
    rows_added: int = 0
    detail: str = ""


# ------------------------------------------------------------------ bookmarks

def _ensure_tables(db_path: Path) -> None:
    with store.connect(db_path) as conn:
        conn.executescript(SYNC_TABLES)


def get_bookmark(db_path: Path, dataset: str, symbol: str) -> datetime | None:
    with store.connect(db_path) as conn:
        conn.executescript(SYNC_TABLES)
        row = conn.execute("SELECT synced_until FROM sync_state WHERE dataset = ? AND symbol = ?",
                           (dataset, symbol)).fetchone()
    return None if row is None else datetime.fromisoformat(row[0])


def _save_bookmark(db_path: Path, result: SyncResult, synced_until: datetime | None) -> None:
    """Record the run. The bookmark moves only when synced_until is given (success)."""

    now = datetime.now(timezone.utc).isoformat()
    with store.connect(db_path) as conn:
        conn.executescript(SYNC_TABLES)
        old = conn.execute("SELECT synced_until FROM sync_state WHERE dataset = ? AND symbol = ?",
                           (result.dataset, result.symbol)).fetchone()
        until = synced_until.isoformat() if synced_until is not None else (old[0] if old else None)
        if until is None:
            return  # never succeeded yet: nothing to bookmark
        status = result.status if not result.detail else f"{result.status}: {result.detail}"
        conn.execute("""
            INSERT INTO sync_state (dataset, symbol, synced_until, last_run_at, last_status, rows_added)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (dataset, symbol) DO UPDATE SET
                synced_until = excluded.synced_until, last_run_at = excluded.last_run_at,
                last_status = excluded.last_status, rows_added = excluded.rows_added""",
            (result.dataset, result.symbol, until, now, status[:300], result.rows_added))


def sync_status(db_path: Path = DATABASE_PATH) -> pd.DataFrame:
    """One row per dataset and symbol: how far the data is complete."""

    if not Path(db_path).is_file():
        return pd.DataFrame(columns=["dataset", "symbol", "synced_until", "last_run_at",
                                     "last_status", "rows_added"])
    with store.connect(db_path) as conn:
        conn.executescript(SYNC_TABLES)
        return pd.read_sql_query("SELECT * FROM sync_state ORDER BY dataset, symbol", conn)


def _windows(start: datetime, end: datetime, days: int):
    while start < end:
        stop = min(start + timedelta(days=days), end)
        yield start, stop
        start = stop


def _polite(fetch: Callable, *args):
    """Call Yahoo with a short pause, retrying once after a rate-limit answer."""
    try:
        return fetch(*args)
    except Exception as error:
        if "RateLimit" not in type(error).__name__ and "Too Many Requests" not in str(error):
            raise
        time.sleep(YAHOO_RETRY_WAIT)
        return fetch(*args)
    finally:
        time.sleep(YAHOO_PAUSE)


# ------------------------------------------------------------------ news

def _latest_news_time(db_path: Path, symbol: str) -> datetime | None:
    with store.connect(db_path) as conn:
        if not store.table_exists(conn, "financial_news"):
            return None
        row = conn.execute("SELECT MAX(published_at) FROM financial_news WHERE symbol = ?",
                           (symbol,)).fetchone()
    return datetime.fromisoformat(row[0]) if row and row[0] else None


def sync_news(db_path: Path, symbols: list[str], provider, analyzer, market_store,
              now: datetime, pause: float = NEWS_CALL_PAUSE) -> list[SyncResult]:
    """Fetch company news from the bookmark (or the newest saved article) up to now."""

    from wealth_investor.agents.data_agent.supplemental_data import normalize_news

    results = []
    oldest_allowed = now - timedelta(days=NEWS_MAX_DAYS)
    for symbol in symbols:
        mark = get_bookmark(db_path, "news", symbol) or _latest_news_time(db_path, symbol)
        start = (mark - NEWS_OVERLAP) if mark else now - timedelta(days=NEWS_FIRST_RUN_DAYS)
        start = max(start, oldest_allowed)
        result = SyncResult("news", symbol, "ok")
        try:
            for a, b in _windows(start, now, NEWS_CHUNK_DAYS):
                raw = provider.fetch((symbol,), a.date(), b.date())
                articles = []
                for sym, item in raw:
                    try:
                        articles.append(normalize_news(sym, item, analyzer, now))
                    except ValueError:
                        continue
                result.rows_added += market_store.insert_news(articles)
                market_store.commit()
                if pause:
                    time.sleep(pause)
        except Exception as error:
            result.status, result.detail = "error", f"{type(error).__name__}: {error}"
            _save_bookmark(db_path, result, None)
        else:
            result.detail = f"from {start.date()}"
            _save_bookmark(db_path, result, now)
        results.append(result)
    return results


# ------------------------------------------------------------------ 1-minute bars

def yahoo_minute_bars(symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(symbol).history(start=start, end=end, interval="1m", auto_adjust=False,
                                     actions=False, prepost=False)


def sync_minute_bars(db_path: Path, symbols: list[str], now: datetime,
                     download: Callable[[str, datetime, datetime], pd.DataFrame] = yahoo_minute_bars
                     ) -> list[SyncResult]:
    """Add 1-minute bars for minutes with no saved bar; live bars are never replaced."""

    results = []
    end = now - BARS_SETTLE
    oldest_allowed = now - timedelta(days=BARS_MAX_DAYS)
    for symbol in symbols:
        mark = get_bookmark(db_path, "bars_1m", symbol)
        start = max(mark if mark else now - timedelta(days=BARS_FIRST_RUN_DAYS), oldest_allowed)
        result = SyncResult("bars_1m", symbol, "ok")
        try:
            for a, b in _windows(start, end, BARS_CHUNK_DAYS):
                frame = _polite(download, symbol, a, b) if download is yahoo_minute_bars \
                    else download(symbol, a, b)
                result.rows_added += _store_missing_bars(db_path, symbol, frame, a, b)
        except Exception as error:
            result.status, result.detail = "error", f"{type(error).__name__}: {error}"
            _save_bookmark(db_path, result, None)
        else:
            result.detail = f"from {start:%Y-%m-%d %H:%M} UTC"
            _save_bookmark(db_path, result, max(end, start))
        results.append(result)
    return results


def _store_missing_bars(db_path: Path, symbol: str, frame: pd.DataFrame,
                        start: datetime, end: datetime) -> int:
    if frame is None or frame.empty:
        return 0
    index = pd.DatetimeIndex(frame.index)
    index = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    frame = frame.set_axis(index)
    frame = frame[(frame.index >= start) & (frame.index < end)]
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
    frame = frame[frame["Close"] > 0]
    if frame.empty:
        return 0

    created = datetime.now(timezone.utc).isoformat()
    with store.connect(db_path) as conn:
        if not store.table_exists(conn, "market_bars"):
            _create_live_tables(db_path)
        have = {row[0] for row in conn.execute(
            "SELECT window_start FROM market_bars WHERE symbol = ? AND interval_seconds = ? "
            "AND window_start >= ? AND window_start < ?",
            (symbol, BAR_SECONDS, start.isoformat(), end.isoformat()))}
        rows = []
        for stamp, bar in frame.iterrows():
            window_start = stamp.to_pydatetime().replace(second=0, microsecond=0)
            key = window_start.isoformat()
            if key in have:
                continue
            have.add(key)
            rows.append((symbol, BAR_SECONDS, key,
                         (window_start + timedelta(seconds=BAR_SECONDS)).isoformat(),
                         float(bar["Open"]), float(bar["High"]), float(bar["Low"]),
                         float(bar["Close"]), float(bar.get("Volume", 0) or 0), 0,
                         BAR_SOURCE, created))
        conn.executemany("""
            INSERT OR IGNORE INTO market_bars (symbol, interval_seconds, window_start, window_end,
                open, high, low, close, volume, trade_count, source, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", rows)
    return len(rows)


def _create_live_tables(db_path: Path) -> None:
    from wealth_investor.agents.data_agent.collect_market_data import LiveMarketStore

    LiveMarketStore(Path(db_path)).close()


# ------------------------------------------------------------------ daily closes

def yahoo_daily(symbol: str, start: str, end_exclusive: str) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(symbol).history(start=start, end=end_exclusive, interval="1d",
                                     auto_adjust=False, actions=False)


def _latest_complete_session(now: datetime) -> str:
    """Today's close counts only after 6 PM New York time, as in the Analysis Agent."""
    ny = pd.Timestamp(now).tz_convert("America/New_York")
    day = ny if ny.time() >= clock_time(18, 0) else ny - pd.Timedelta(days=1)
    return day.strftime("%Y-%m-%d")


def sync_daily(db_path: Path, symbols: list[str], now: datetime,
               download: Callable[[str, str, str], pd.DataFrame] = yahoo_daily) -> list[SyncResult]:
    results = []
    latest = _latest_complete_session(now)
    end_exclusive = (pd.Timestamp(latest) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for symbol in symbols:
        with store.connect(db_path) as conn:
            row = conn.execute("SELECT MAX(date) FROM daily_history WHERE symbol = ?",
                               (symbol,)).fetchone()
        last = row[0] if row and row[0] else None
        start = ((pd.Timestamp(last) - pd.Timedelta(days=DAILY_OVERLAP_DAYS)).strftime("%Y-%m-%d")
                 if last else DAILY_FIRST_DATE)
        result = SyncResult("daily", symbol, "ok")
        try:
            source = (_polite(download, symbol, start, end_exclusive) if download is yahoo_daily
                      else download(symbol, start, end_exclusive))
            if source is None or source.empty:
                frame = pd.DataFrame()
            else:
                close_col = "Adj Close" if "Adj Close" in source.columns else "Close"
                frame = pd.DataFrame({
                    "date": pd.DatetimeIndex(source.index).strftime("%Y-%m-%d"),
                    "symbol": symbol,
                    "close": pd.to_numeric(source["Close"], errors="coerce").to_numpy(),
                    "adjusted_close": pd.to_numeric(source[close_col], errors="coerce").to_numpy(),
                })
                frame = frame[(frame["date"] <= latest) & (frame["close"] > 0)]
                frame = frame.dropna(subset=["close", "adjusted_close"])
                frame = frame.sort_values("date").drop_duplicates("date", keep="last")
                frame["daily_return"] = frame["adjusted_close"].pct_change(fill_method=None)
                if last:  # first row only gives the base for the next day's return
                    frame = frame.iloc[1:]
                frame = frame[frame["date"] > last] if last else frame
            if not frame.empty:
                store.save_history(frame, db_path)
            result.rows_added = len(frame)
        except Exception as error:
            result.status, result.detail = "error", f"{type(error).__name__}: {error}"
            _save_bookmark(db_path, result, None)
        else:
            result.detail = f"up to {latest}"
            _save_bookmark(db_path, result, now)
        results.append(result)
    return results


# ------------------------------------------------------------------ savings rates

def snapshot_savings_rates(db_path: Path, now: datetime) -> SyncResult:
    """Keep every savings rate ever seen; the live table only holds the current one."""

    result = SyncResult("savings_rates", "ALL", "ok")
    with store.connect(db_path) as conn:
        conn.executescript(SYNC_TABLES)
        if not store.table_exists(conn, "bank_savings_rates"):
            result.status, result.detail = "skipped", "no savings rates collected yet"
            return result
        before = conn.total_changes
        conn.execute("""
            INSERT OR IGNORE INTO bank_savings_rate_history
                (product_key, bank_name, product_name, annual_rate, effective_date, first_seen_at)
            SELECT product_key, bank_name, product_name, annual_rate, effective_date, ?
            FROM bank_savings_rates""", (now.isoformat(),))
        result.rows_added = conn.total_changes - before
    _save_bookmark(db_path, result, now)
    return result


# ------------------------------------------------------------------ CBE exchange rates

_HIDDEN = ("__RequestVerificationToken", "uid", "DataSourceId", "FallbackUrl", "LanguageName")
_CELL = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_ROW = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")


def parse_cbe_table(page: str) -> list[tuple[str, str, float, float]]:
    """Rows of the CBE result table as (YYYY-MM-DD, currency, buy, sell)."""
    rows = []
    for row in _ROW.findall(page):
        cells = [html.unescape(_TAG.sub("", c)).strip() for c in _CELL.findall(row)]
        if len(cells) < 4 or cells[0].lower() == "date":
            continue
        try:
            day = datetime.strptime(cells[0], "%d/%m/%Y").date().isoformat()
            rows.append((day, cells[1], float(cells[2].replace(",", "")),
                         float(cells[3].replace(",", ""))))
        except ValueError:
            continue
    return rows


class CbeClient:
    """Asks the CBE historical-data form the way its own page does."""

    def __init__(self, timeout: int = 30) -> None:
        import requests

        self.session = requests.Session()
        self.session.headers.update(CBE_HEADERS)
        self.timeout = timeout
        self.form: dict[str, str] | None = None

    def _load_form(self) -> dict[str, str]:
        page = self.session.get(CBE_PAGE, timeout=self.timeout)
        page.raise_for_status()
        if "Request Rejected" in page.text:
            raise RuntimeError("the CBE website rejected the request (firewall)")
        form = {}
        for name in _HIDDEN:
            match = (re.search(r'name="%s"[^>]*value="([^"]*)"' % re.escape(name), page.text)
                     or re.search(r'value="([^"]*)"[^>]*name="%s"' % re.escape(name), page.text))
            if not match:
                raise RuntimeError(f"the CBE page layout changed ({name} not found)")
            form[name] = html.unescape(match.group(1))
        return form

    def fetch(self, start: date, end: date,
              currencies: list[str] = CBE_CURRENCIES) -> list[tuple[str, str, float, float]]:
        if self.form is None:
            self.form = self._load_form()
        data = list(self.form.items()) + [
            ("FromDateRaw", start.strftime("%d/%m/%Y")), ("ToDateRaw", end.strftime("%d/%m/%Y")),
            *[("SelectedSelectOptions", c) for c in currencies], ("SubmitAction", "1")]
        response = self.session.post(CBE_API, data=data, timeout=self.timeout,
                                     headers={"X-Requested-With": "XMLHttpRequest", "Referer": CBE_PAGE})
        response.raise_for_status()
        if "Request Rejected" in response.text:
            raise RuntimeError("the CBE website rejected the request (firewall)")
        return parse_cbe_table(response.text)


def sync_cbe_rates(db_path: Path, now: datetime, client=None,
                   pause: float = CBE_PAUSE) -> SyncResult:
    """Fill CBE exchange rates from the bookmark (or 25 Nov 2014) up to today."""

    result = SyncResult("cbe_fx", "ALL", "ok")
    mark = get_bookmark(db_path, "cbe_fx", "ALL")
    start = (mark.date() - timedelta(days=CBE_OVERLAP_DAYS)) if mark else CBE_FIRST_DATE
    start = max(start, CBE_FIRST_DATE)
    end = now.date()
    try:
        client = client or CbeClient()
        collected = now.isoformat()
        day = start
        while day <= end:
            stop = min(day + timedelta(days=CBE_CHUNK_DAYS - 1), end)
            rows = client.fetch(day, stop)
            with store.connect(db_path) as conn:
                conn.executescript(SYNC_TABLES)
                before = conn.execute("SELECT COUNT(*) FROM cbe_exchange_rates").fetchone()[0]
                conn.executemany("""
                    INSERT INTO cbe_exchange_rates (date, currency, buy, sell, collected_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT (date, currency) DO UPDATE SET
                        buy = excluded.buy, sell = excluded.sell""",
                    [(d, c, b, s, collected) for d, c, b, s in rows])
                result.rows_added += conn.execute(
                    "SELECT COUNT(*) FROM cbe_exchange_rates").fetchone()[0] - before
            day = stop + timedelta(days=1)
            if pause and day <= end:
                time.sleep(pause)
    except Exception as error:
        result.status, result.detail = "error", f"{type(error).__name__}: {error}"
        _save_bookmark(db_path, result, None)
    else:
        result.detail = f"from {start.isoformat()}"
        _save_bookmark(db_path, result, now)
    return result


# ------------------------------------------------------------------ run everything

def _news_tools(config: dict):
    """(provider, analyzer, market_store) or a reason why news is skipped."""

    from wealth_investor.agents.data_agent.collect_market_data import LiveMarketStore
    from wealth_investor.agents.data_agent.supplemental_data import (
        FinnhubCompanyNewsProvider, VaderHeadlineSentiment,
    )

    if not config.get("news_enabled", False):
        return "news collection is turned off in configs/data_live.json"
    key = os.environ.get(config["api_key_env"], "").strip()
    if not key:
        return f"{config['api_key_env']} is not set in .env"
    try:
        provider = FinnhubCompanyNewsProvider(key)
        analyzer = VaderHeadlineSentiment()
    except RuntimeError as error:
        return str(error)
    return provider, analyzer, LiveMarketStore


def run_sync(db_path: Path = DATABASE_PATH, now: datetime | None = None,
             datasets: tuple[str, ...] = ("news", "bars_1m", "daily", "savings_rates", "cbe_fx"),
             log: Callable[[str], None] = print) -> list[SyncResult]:
    """Fill every gap since the last run. Safe to run any time, as often as wanted."""

    from wealth_investor.agents.data_agent.collect_market_data import (
        DEFAULT_CONFIG, LiveMarketStore, load_config,
    )

    load_env()
    now = now or datetime.now(timezone.utc)
    db_path = Path(db_path)
    config = load_config(DEFAULT_CONFIG)
    symbols = [asset["symbol"] for asset in config["assets"]]
    _ensure_tables(db_path)
    live = LiveMarketStore(db_path)  # creates the live tables and the asset list news needs
    try:
        live.upsert_assets(config["assets"])
    finally:
        live.close()

    results: list[SyncResult] = []
    if "news" in datasets:
        tools = _news_tools(config)
        news_symbols = list(config.get("news_symbols") or symbols)
        if isinstance(tools, str):
            results += [SyncResult("news", s, "skipped", detail=tools) for s in news_symbols]
        else:
            provider, analyzer, store_class = tools
            market_store = store_class(db_path)
            try:
                results += sync_news(db_path, news_symbols, provider, analyzer, market_store, now)
            finally:
                market_store.close()
    if "bars_1m" in datasets:
        results += sync_minute_bars(db_path, symbols, now)
    if "daily" in datasets:
        results += sync_daily(db_path, symbols, now)
    if "savings_rates" in datasets:
        results.append(snapshot_savings_rates(db_path, now))
    if "cbe_fx" in datasets:
        results.append(sync_cbe_rates(db_path, now))

    for r in results:
        log(f"sync {r.dataset:13} {r.symbol:7} {r.status:7} +{r.rows_added:<6} {r.detail}")
    errors = [r for r in results if r.status == "error"]
    store.heartbeat("sync", "error" if errors else "ok",
                    f"{sum(r.rows_added for r in results)} rows added, {len(errors)} errors", db_path)
    return results


def main() -> None:
    results = run_sync()
    added = sum(r.rows_added for r in results)
    print(f"Done: {added} rows added; data is complete up to now where the sources allow.")


if __name__ == "__main__":
    main()
