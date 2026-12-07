"""Gap sync: after the PC was off, the next run fills exactly what was missed."""

import sqlite3
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from wealth_investor.agents.data_agent.collect_market_data import LiveMarketStore
from wealth_investor.data_agents import store, sync

NOW = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)
ASSETS = [{"symbol": "AAPL", "name": "Apple", "asset_type": "stock", "currency": "USD"}]


def market_db(tmp_path):
    path = tmp_path / "market.sqlite3"
    live = LiveMarketStore(path)
    live.upsert_assets(ASSETS)
    live.close()
    return path


def count(path, sql, *args):
    with sqlite3.connect(path) as db:
        return db.execute(sql, args).fetchone()[0]


# ------------------------------------------------------------------ news

class FakeNews:
    """One article per day at noon UTC; remembers the ranges it was asked for."""

    def __init__(self):
        self.calls = []

    def fetch(self, symbols, start: date, end: date):
        self.calls.append((start, end))
        out, day = [], start
        while day <= end:
            stamp = int(datetime(day.year, day.month, day.day, 12, tzinfo=timezone.utc).timestamp())
            for symbol in symbols:
                out.append((symbol, {"id": f"{symbol}-{day}", "headline": f"News on {day}",
                                     "datetime": stamp, "source": "Test", "url": "u"}))
            day += timedelta(days=1)
        return out


class FakeSentiment:
    def analyze(self, text):
        return "neutral", 0.0


def run_news(path, provider, now):
    live = LiveMarketStore(path)
    try:
        return sync.sync_news(path, ["AAPL"], provider, FakeSentiment(), live, now, pause=0)
    finally:
        live.close()


def test_news_first_run_then_catch_up_after_days_off(tmp_path):
    path = market_db(tmp_path)

    first = run_news(path, FakeNews(), NOW)
    assert first[0].status == "ok"
    days_first = count(path, "SELECT COUNT(*) FROM financial_news")
    assert days_first >= sync.NEWS_FIRST_RUN_DAYS
    assert sync.get_bookmark(path, "news", "AAPL") == NOW

    # PC off for 10 days: the next run starts one day before the bookmark
    later = NOW + timedelta(days=10)
    provider = FakeNews()
    second = run_news(path, provider, later)
    assert provider.calls[0][0] == (NOW - sync.NEWS_OVERLAP).date()
    assert second[0].rows_added == 10  # the 10 missed days; the overlap day is not duplicated
    assert count(path, "SELECT COUNT(*) FROM financial_news") == days_first + 10
    assert sync.get_bookmark(path, "news", "AAPL") == later


def test_news_gap_never_reaches_past_what_finnhub_keeps(tmp_path):
    path = market_db(tmp_path)
    run_news(path, FakeNews(), NOW)
    provider = FakeNews()
    run_news(path, provider, NOW + timedelta(days=500))  # off for 500 days
    assert provider.calls[0][0] >= (NOW + timedelta(days=500 - sync.NEWS_MAX_DAYS)).date()


class BrokenNews:
    def fetch(self, symbols, start, end):
        raise ConnectionError("offline")


def test_failed_news_fetch_keeps_the_bookmark(tmp_path):
    path = market_db(tmp_path)
    run_news(path, FakeNews(), NOW)
    result = run_news(path, BrokenNews(), NOW + timedelta(days=3))
    assert result[0].status == "error"
    assert sync.get_bookmark(path, "news", "AAPL") == NOW  # next run retries the same gap


# ------------------------------------------------------------------ 1-minute bars

def minute_frame(start, minutes, price=100.0):
    index = pd.date_range(start, periods=minutes, freq="1min", tz="UTC").tz_convert("America/New_York")
    return pd.DataFrame({"Open": price, "High": price + 1, "Low": price - 1,
                         "Close": price, "Volume": 10.0}, index=index)


def test_bars_fill_only_minutes_the_live_agent_missed(tmp_path):
    path = market_db(tmp_path)
    gap_start = NOW - timedelta(hours=3)
    # the live agent saved the first 30 minutes of the window itself
    with sqlite3.connect(path) as db:
        for i in range(30):
            ws = (gap_start + timedelta(minutes=i)).isoformat()
            we = (gap_start + timedelta(minutes=i + 1)).isoformat()
            db.execute("INSERT INTO market_bars VALUES ('AAPL', 60, ?, ?, 1, 1, 1, 1, 1, 1, 'finnhub', ?)",
                       (ws, we, ws))

    def download(symbol, start, end):
        return minute_frame(gap_start, 120)

    result = sync.sync_minute_bars(path, ["AAPL"], NOW, download)
    assert result[0].status == "ok" and result[0].rows_added == 90
    assert count(path, "SELECT COUNT(*) FROM market_bars WHERE source = 'finnhub'") == 30
    assert count(path, "SELECT COUNT(*) FROM market_bars WHERE source = ?", sync.BAR_SOURCE) == 90

    again = sync.sync_minute_bars(path, ["AAPL"], NOW, download)  # nothing new to add
    assert again[0].rows_added == 0


def test_bars_never_ask_beyond_what_yahoo_keeps(tmp_path):
    path = market_db(tmp_path)
    asked = []

    def download(symbol, start, end):
        asked.append((start, end))
        return pd.DataFrame()

    sync.sync_minute_bars(path, ["AAPL"], NOW, download)
    sync.sync_minute_bars(path, ["AAPL"], NOW + timedelta(days=90), download)  # off 90 days
    assert min(s for s, _ in asked[1:]) >= NOW + timedelta(days=90 - sync.BARS_MAX_DAYS)
    assert all(e - s <= timedelta(days=sync.BARS_CHUNK_DAYS) for s, e in asked)


# ------------------------------------------------------------------ daily closes

def daily_frame(first, last):
    days = pd.bdate_range(first, last)
    prices = [100.0 + i for i in range(len(days))]
    return pd.DataFrame({"Close": prices, "Adj Close": prices}, index=days)


def test_daily_adds_only_new_days_with_correct_returns(tmp_path):
    path = market_db(tmp_path)
    full = daily_frame("2026-11-02", "2026-12-04")

    def download(symbol, start, end_exclusive):
        return full[(full.index >= start) & (full.index < end_exclusive)]

    store.save_history(pd.DataFrame({"date": ["2026-11-20"], "symbol": ["AAPL"],
                                     "close": [114.0], "adjusted_close": [114.0],
                                     "daily_return": [0.01]}), path)
    result = sync.sync_daily(path, ["AAPL"], NOW, download)  # 20:00 UTC = 15:00 New York
    assert result[0].rows_added > 0
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT date, adjusted_close, daily_return FROM daily_history "
                          "WHERE symbol='AAPL' ORDER BY date").fetchall()
    assert rows[0] == ("2026-11-20", 114.0, 0.01)          # existing day untouched
    assert rows[-1][0] == "2026-12-03"                      # today's close is not final yet
    assert abs(rows[1][2] - (rows[1][1] / rows[0][1] - 1)) < 1e-12


# ------------------------------------------------------------------ savings rates

def test_savings_rate_history_keeps_old_rates(tmp_path):
    path = market_db(tmp_path)

    def set_rate(rate, effective):
        with sqlite3.connect(path) as db:
            db.execute("DELETE FROM bank_savings_rates")
            db.execute("""INSERT INTO bank_savings_rates (product_key, bank_name, product_name, currency,
                          annual_rate, minimum_balance, interest_frequency, effective_date, source,
                          collected_at) VALUES ('bm-usd', 'Banque Misr', 'Al Mongez', 'USD', ?, 0,
                          'monthly', ?, 'test', 'now')""", (rate, effective))

    set_rate(0.0176, "2026-11-01")
    sync.snapshot_savings_rates(path, NOW)
    sync.snapshot_savings_rates(path, NOW + timedelta(hours=6))  # same rate: no new row
    set_rate(0.0150, "2026-12-01")
    sync.snapshot_savings_rates(path, NOW + timedelta(days=1))
    with sqlite3.connect(path) as db:
        rates = db.execute("SELECT annual_rate FROM bank_savings_rate_history ORDER BY first_seen_at").fetchall()
    assert rates == [(0.0176,), (0.015,)]


def test_status_lists_bookmarks(tmp_path):
    path = market_db(tmp_path)
    run_news(path, FakeNews(), NOW)
    status = sync.sync_status(path)
    assert list(status["dataset"]) == ["news"] and status.loc[0, "symbol"] == "AAPL"


# ------------------------------------------------------------------ CBE exchange rates

CBE_HTML = """<div id="api-data"><table><thead><tr><th>Date</th><th>Currency</th><th>Buy</th>
<th>Sell</th></tr></thead><tbody><tr><td>03/12/2026</td><td>US Dollar</td><td>53.8714</td>
<td>53.9714</td></tr><tr><td>03/12/2026</td><td>Euro</td><td>58.7147</td><td>59.0560</td></tr>
</tbody></table></div>"""


def test_cbe_table_is_read_into_iso_dates():
    assert sync.parse_cbe_table(CBE_HTML) == [
        ("2026-12-03", "US Dollar", 53.8714, 53.9714), ("2026-12-03", "Euro", 58.7147, 59.056)]
    assert sync.parse_cbe_table("<p>There are no matching results.</p>") == []


class FakeCbe:
    """One US Dollar rate per weekday; remembers the ranges asked for."""

    def __init__(self):
        self.calls = []

    def fetch(self, start, end, currencies=None):
        self.calls.append((start, end))
        rows, day = [], start
        while day <= end:
            if day.weekday() < 5:
                rows.append((day.isoformat(), "US Dollar", 50.0, 50.1))
            day += timedelta(days=1)
        return rows


def test_cbe_first_run_fills_from_2014_then_catches_up(tmp_path):
    path = market_db(tmp_path)
    fake = FakeCbe()
    first = sync.sync_cbe_rates(path, NOW, fake, pause=0)
    assert first.status == "ok"
    assert fake.calls[0][0] == sync.CBE_FIRST_DATE
    assert all((e - s).days < sync.CBE_CHUNK_DAYS for s, e in fake.calls)  # a year per request
    total = count(path, "SELECT COUNT(*) FROM cbe_exchange_rates")
    assert count(path, "SELECT MIN(date) FROM cbe_exchange_rates") == "2014-11-25"

    later = NOW + timedelta(days=14)  # PC off for two weeks
    again = FakeCbe()
    second = sync.sync_cbe_rates(path, later, again, pause=0)
    assert len(again.calls) == 1  # the whole gap in one request
    assert again.calls[0][0] == NOW.date() - timedelta(days=sync.CBE_OVERLAP_DAYS)
    assert second.rows_added == 10  # ten weekdays; the overlap days are not duplicated
    assert count(path, "SELECT COUNT(*) FROM cbe_exchange_rates") == total + 10


def test_cbe_failure_keeps_the_bookmark(tmp_path):
    path = market_db(tmp_path)
    sync.sync_cbe_rates(path, NOW, FakeCbe(), pause=0)

    class Blocked:
        def fetch(self, start, end, currencies=None):
            raise RuntimeError("the CBE website rejected the request (firewall)")

    result = sync.sync_cbe_rates(path, NOW + timedelta(days=5), Blocked(), pause=0)
    assert result.status == "error" and "firewall" in result.detail
    assert sync.get_bookmark(path, "cbe_fx", "ALL") == NOW
