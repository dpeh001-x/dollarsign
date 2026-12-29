"""Offline tests for the daily-bar rules: which session is finished, and what
the price and VIX loaders do around a market's close.

The clock (sessions.now_utc) and the downloads are replaced, so there is no
network.

Run:
    python test_sessions.py        (or: pytest test_sessions.py)
"""
from __future__ import annotations

import sys
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import macro as macro_src
from data import sessions
from data import sources


def utc(month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(2026, month, day, hour, minute, tzinfo=timezone.utc)


def bars(end: str, n: int = 30, every_day: bool = False) -> pd.DataFrame:
    idx = pd.date_range(end=end, periods=n, freq="D" if every_day else "B", tz="UTC", name="date")
    close = 100.0 + np.arange(n, dtype=float)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                         "volume": 1_000_000.0}, index=idx)


@contextmanager
def clock(now: datetime):
    """Set the time; the yielded dict's "now" can be moved on."""
    state = {"now": now}
    with mock.patch.object(sessions, "now_utc", lambda: state["now"]):
        yield state


def hourly(day: str, tz: str, closes: tuple[float, ...], volume: float = 100_000.0) -> pd.DataFrame:
    """One session of hourly bars from 09:30, stamped in the exchange's time zone as Yahoo does."""
    idx = pd.date_range(f"{day} 09:30", periods=len(closes), freq="h", tz=tz, name="date")
    close = np.array(closes, dtype=float)
    return pd.DataFrame({"open": close - 0.5, "high": close + 1, "low": close - 1, "close": close,
                         "volume": volume}, index=idx)


NO_HOURLY = hourly("2026-01-02", "UTC", ())


@contextmanager
def price_source(history: pd.DataFrame, honours_end: bool = True, hours: pd.DataFrame = NO_HOURLY):
    """sources.get_bars over an empty cache folder and a fake download.
    Yields a dict: "history", "hours", "down" and "hours_down" can be changed,
    "asked" lists the `end` of each daily download and "asked_hours" of each
    hourly one."""
    src = {"history": history, "hours": hours, "down": False, "hours_down": False, "asked": [], "asked_hours": []}

    def download(symbol, start, end, timeframe="1Day"):
        if timeframe == "1Hour":
            src["asked_hours"].append(end)
            if src["hours_down"]:
                raise RuntimeError("Yahoo is not answering")
            return src["hours"].copy()
        src["asked"].append(end)
        if src["down"]:
            raise RuntimeError("Yahoo is not answering")
        h = src["history"]
        return (h[h.index < pd.Timestamp(end, tz="UTC")] if honours_end else h).copy()

    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(sources, "CACHE_DIR", Path(tmp)), \
            mock.patch.object(sources, "SOURCE_ORDER_AUTO", ("yfinance",)), \
            mock.patch.object(sources, "_fetch_yfinance", download):
        yield src


def newest(df: pd.DataFrame) -> date:
    return df.index[-1].date()


def day(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def without(df: pd.DataFrame, *days: str) -> pd.DataFrame:
    return df.drop([day(d) for d in days])


def new_york_hours(daily: pd.DataFrame, *days: str) -> pd.DataFrame:
    """Hourly bars for `days`, ending on the close `daily` has for each and
    adding up to half of its million shares."""
    return pd.concat([hourly(d, "America/New_York", (90.0,) * 6 + (daily.loc[day(d), "close"],), volume=500_000 / 7)
                      for d in days])


# ─── Which session is finished ──────────────────────────────────────────
def test_each_symbol_is_given_its_market():
    market = lambda s: sessions.market_for(s).name
    assert [market(s) for s in ("AAPL", "spy", "BRK-B", "^GSPC", "^VIX")] == ["US"] * 5
    assert [market(s) for s in ("0700.HK", "0005.hk", "^HSI")] == ["Hong Kong"] * 3
    assert [market(s) for s in ("BTC-USD", "ETH-USD", "BTC/USD", "X:BTCUSD", "BTCUSD", "EURUSD=X", "ES=F")] \
        == ["Round the clock"] * 7
    assert [market(s) for s in ("VOD.L", "7203.T", "D05.SI", "^N225")] == ["Other exchange"] * 4


def test_hong_kong_session_counts_45_minutes_after_its_close():
    last = lambda now: sessions.last_complete_session("0700.HK", now)
    assert last(utc(12, 23, 3)) == date(2026, 12, 22)          # 11:00 Wednesday, trading
    assert last(utc(12, 23, 8, 54)) == date(2026, 12, 22)      # 16:54, shut but not settled
    assert last(utc(12, 23, 8, 55)) == date(2026, 12, 23)      # 16:55
    assert last(utc(12, 23, 23)) == date(2026, 12, 23)         # 07:00 Thursday, before the open
    assert sessions.bars_end("0700.HK", utc(12, 23, 9)) == "2026-12-24"


def test_new_york_session_follows_daylight_saving():
    last = lambda now: sessions.last_complete_session("SPY", now)
    assert last(utc(12, 22, 21, 59)) == date(2026, 12, 21)     # winter: 16:59 in New York
    assert last(utc(12, 22, 22)) == date(2026, 12, 22)         # 17:00
    assert last(utc(7, 15, 20, 59)) == date(2026, 7, 14)       # summer: 16:59 in New York
    assert last(utc(7, 15, 21)) == date(2026, 7, 15)           # 17:00, an hour earlier in UTC


def test_weekends_have_no_session_except_round_the_clock():
    saturday, monday_morning = utc(12, 19, 12), utc(12, 21, 1)             # 09:00 Monday in Hong Kong
    for symbol in ("SPY", "0700.HK", "VOD.L"):
        assert sessions.last_complete_session(symbol, saturday) == date(2026, 12, 18)
        assert sessions.last_complete_session(symbol, monday_morning) == date(2026, 12, 18)
    assert sessions.last_complete_session("BTC-USD", saturday) == date(2026, 12, 18)
    assert sessions.last_complete_session("BTC-USD", utc(12, 20, 12)) == date(2026, 12, 19)   # Saturday's bar


def test_other_markets_wait_for_the_utc_day_to_end():
    for symbol in ("BTC-USD", "VOD.L"):
        assert sessions.last_complete_session(symbol, utc(12, 23, 23, 59)) == date(2026, 12, 22)
        assert sessions.last_complete_session(symbol, utc(12, 24, 0, 44)) == date(2026, 12, 22)
        assert sessions.last_complete_session(symbol, utc(12, 24, 0, 45)) == date(2026, 12, 23)


# ─── Prices around the close ────────────────────────────────────────────
def test_a_bar_for_a_session_still_trading_is_never_returned():
    """Even from a source that hands over today's part-made bar (Polygon counts
    `end` in; Yahoo has one whenever the range reaches today)."""
    through_today = bars(end="2026-12-23")
    with clock(utc(12, 23, 3)), price_source(through_today, honours_end=False):      # 11:00 in Hong Kong
        assert newest(sources.get_bars("0700.HK", "2026-01-01")) == date(2026, 12, 22)
    with clock(utc(12, 23, 9)), price_source(through_today, honours_end=False):      # 17:00
        assert newest(sources.get_bars("0700.HK", "2026-01-01")) == date(2026, 12, 23)
    with clock(utc(12, 23, 15)), price_source(through_today, honours_end=False):     # 10:00 in New York
        assert newest(sources.get_bars("SPY", "2026-01-01")) == date(2026, 12, 22)
        assert newest(sources.get_bars("SPY", "2026-01-01", "2026-12-31")) == date(2026, 12, 22)   # asking for more


def test_a_download_and_the_file_saved_from_it_are_the_same_frame():
    """Yahoo's dates come in seconds and a parquet file hands them back in
    milliseconds. The app's model cache is keyed on the frame, so a difference
    would score the same prices again on the second page load."""
    in_seconds = lambda df: df.set_axis(df.index.as_unit("s"))
    with clock(utc(12, 23, 9)), price_source(in_seconds(bars(end="2026-12-23"))):
        fresh, saved = (sources.get_bars("0700.HK", "2026-01-01") for _ in range(2))
    pd.testing.assert_frame_equal(fresh, saved, check_freq=False)   # freq: only the fake bars have one
    assert (pd.util.hash_pandas_object(fresh) == pd.util.hash_pandas_object(saved)).all()

    history = in_seconds(bars(end="2026-12-22"))
    with tempfile.TemporaryDirectory() as tmp, clock(utc(12, 23, 9)), \
            mock.patch.object(macro_src, "_CACHE_DIR", Path(tmp)), \
            mock.patch.object(macro_src, "_download_vix", lambda *a, **k: history.copy()):
        fresh, saved = (macro_src.get_vix("2026-01-01", "2026-12-24") for _ in range(2))
    pd.testing.assert_frame_equal(fresh, saved, check_freq=False)


def test_an_earlier_end_is_respected_and_downloaded_once():
    with clock(utc(12, 23, 9)), price_source(bars(end="2026-12-23")) as src:
        for _ in range(2):
            assert newest(sources.get_bars("0700.HK", "2026-01-01", "2026-12-10")) == date(2026, 12, 9)
        assert src["asked"] == ["2026-12-10"]


def test_a_day_yahoo_lists_without_prices_is_built_from_its_hourly_bars():
    """Seen on 23 Dec 2026: hours after the Hong Kong close the day's row had a
    volume and no prices, while the hourly bars had the whole session."""
    daily = bars(end="2026-12-23")
    daily.iloc[-1, :4] = np.nan                                 # open, high, low, close
    daily.iloc[-1, 4] = 4_598_959.0                             # not to be trusted: see the next test
    session = hourly("2026-12-23", "Asia/Hong_Kong", (360.0, 368.0, 361.6, 361.4, 360.2, 363.0, 360.6))
    with clock(utc(12, 23, 16, 15)), price_source(daily, hours=session) as src:      # 00:15 on Thursday
        got = sources.get_bars("0700.HK", "2026-01-01")
        assert newest(got) == date(2026, 12, 23)
        assert got.iloc[-1].to_dict() == {"open": 359.5, "high": 369.0, "low": 359.0, "close": 360.6,
                                          "volume": 700_000.0}             # the seven hours' volume
        assert got.index.is_monotonic_increasing and got.index.is_unique
        sources.get_bars("0700.HK", "2026-01-01")
        assert len(src["asked"]) == 1                                      # complete: kept, not asked for again


def test_a_day_yahoo_leaves_out_is_built_with_its_volume_scaled_up():
    """Seen the same day for New York: no row for 22 Dec at all, or one whose
    volume was the 23rd's running total. Hourly volumes add up to about half
    the day's there, so they are scaled by the sessions both series have."""
    daily = bars(end="2026-12-21")                                         # 1,000,000 a day
    hours = pd.concat([
        hourly("2026-12-18", "America/New_York", (101.0,) * 7, volume=50_000.0),     # 350,000 of that day's million
        hourly("2026-12-21", "America/New_York", (102.0,) * 7, volume=50_000.0),
        hourly("2026-12-22", "America/New_York", (103.0, 104.0, 105.0, 104.0, 103.0, 104.0, 104.5), volume=60_000.0),
        hourly("2026-12-23", "America/New_York", (110.0, 111.0)),                    # today, still trading
    ])
    with clock(utc(12, 23, 16)), price_source(daily, hours=hours):                   # 11:00 Wednesday in New York
        got = sources.get_bars("SPY", "2026-01-01")
    assert newest(got) == date(2026, 12, 22)                                         # and nothing of today
    assert got["close"].iloc[-1] == 104.5
    assert round(got["volume"].iloc[-1]) == 1_200_000                                # 420,000 x (1,000,000 / 350,000)


def test_a_holiday_has_no_hourly_bars_and_adds_nothing():
    last_session = hourly("2026-12-24", "Asia/Hong_Kong", (100.0,) * 7)
    with clock(utc(12, 25, 9)), price_source(bars(end="2026-12-24"), hours=last_session):
        assert newest(sources.get_bars("0700.HK", "2026-01-01")) == date(2026, 12, 24)


# ─── Days left out in the middle ────────────────────────────────────────
WEEK = ("2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23")


def test_a_day_left_out_before_later_ones_is_built_from_hourly_bars():
    """Seen on 23 Dec 2026 for US symbols: rows for the 21st and the 23rd,
    none for the 22nd, so the page compared the 23rd's close with the 21st's."""
    full = sources.in_ns(bars(end="2026-12-23"))
    with clock(utc(12, 23, 23)), \
            price_source(without(full, "2026-12-22"), hours=new_york_hours(full, *WEEK)) as src:
        got = sources.get_bars("AAPL", "2026-01-01")
        assert got.index.equals(full.index)                                # the 22nd is back, in its place
        built = got.loc[day("2026-12-22")]
        assert built["close"] == full["close"].iloc[-2] and round(built["volume"]) == 1_000_000
        pd.testing.assert_frame_equal(without(got, "2026-12-22"), without(full, "2026-12-22"), check_freq=False)
        sources.get_bars("AAPL", "2026-01-01")
        assert len(src["asked"]) == len(src["asked_hours"]) == 1           # and the file has it


def test_a_day_left_without_prices_before_later_ones_does_not_lend_its_volume():
    full = bars(end="2026-12-23")
    daily = full.copy()
    daily.loc[day("2026-12-22")] = [np.nan] * 4 + [77_000_000.0]           # the next session's running total
    with clock(utc(12, 23, 23)), price_source(daily, hours=new_york_hours(full, *WEEK)):
        built = sources.get_bars("AAPL", "2026-01-01").loc[day("2026-12-22")]
    assert built["close"] == full["close"].iloc[-2] and round(built["volume"]) == 1_000_000


def test_filling_an_earlier_day_adds_nothing_of_a_session_still_trading():
    full = bars(end="2026-12-24")
    hours = new_york_hours(full, *WEEK, "2026-12-24")
    with clock(utc(12, 24, 16)), price_source(without(full, "2026-12-22"), hours=hours):   # 11:00 on Thursday
        got = sources.get_bars("AAPL", "2026-01-01")
    assert day("2026-12-22") in got.index and newest(got) == date(2026, 12, 23)


def test_nothing_missing_means_no_hourly_download():
    gap_long_ago = without(bars(end="2026-12-23"), "2026-12-04")           # out of hourly reach: left alone
    with clock(utc(12, 23, 23)), price_source(bars(end="2026-12-23")) as src:
        sources.get_bars("AAPL", "2026-01-01")
        src["history"] = gap_long_ago
        assert day("2026-12-04") not in sources.get_bars("MSFT", "2026-01-01").index
        assert len(src["asked"]) == 2 and src["asked_hours"] == []


def test_a_holiday_is_looked_up_once_and_not_every_session_after_it():
    """Friday 25 Dec again, once Monday has closed: a weekday with no bar, like a day left out."""
    full = bars(end="2026-12-30")
    history = without(full, "2026-12-25")
    with clock(utc(12, 28, 23)) as time, \
            price_source(history, hours=new_york_hours(full, *WEEK, "2026-12-24", "2026-12-28")) as src:
        for today in (28, 29, 30):
            time["now"] = utc(12, today, 23)
            got = sources.get_bars("AAPL", "2026-01-01")
            assert newest(got) == date(2026, 12, today) and day("2026-12-25") not in got.index
        assert len(src["asked"]) == 3 and len(src["asked_hours"]) == 1

        # A day left out later is still looked up, and the holiday still adds nothing.
        src["history"] = without(history, "2026-12-29")
        src["hours"] = new_york_hours(full, *WEEK, "2026-12-24", "2026-12-28", "2026-12-29", "2026-12-30")
        got = sources.get_bars("AAPL", "2026-01-02")
        assert day("2026-12-29") in got.index and day("2026-12-25") not in got.index
        assert len(src["asked_hours"]) == 2


def test_hourly_bars_that_stop_before_the_day_do_not_make_it_a_holiday():
    full = bars(end="2026-12-23")
    with clock(utc(12, 23, 23)), \
            price_source(without(full, "2026-12-22"), hours=new_york_hours(full, *WEEK[:3])) as src:
        assert day("2026-12-22") not in sources.get_bars("AAPL", "2026-01-01").index
        src["hours_down"] = True                                           # no answer says nothing either
        assert day("2026-12-22") not in sources.get_bars("AAPL", "2026-01-02").index
        src["hours_down"], src["hours"] = False, new_york_hours(full, *WEEK)
        assert day("2026-12-22") in sources.get_bars("AAPL", "2026-01-03").index


def test_an_earlier_end_is_filled_only_up_to_it():
    full = bars(end="2026-12-23")
    with clock(utc(12, 23, 23)), \
            price_source(without(full, "2026-12-18", "2026-12-22"), hours=new_york_hours(full, *WEEK)):
        got = sources.get_bars("AAPL", "2026-01-01", "2026-12-22")
    assert day("2026-12-18") in got.index and newest(got) == date(2026, 12, 21)


def test_a_day_built_from_before_a_dividend_is_lowered_like_its_neighbours():
    """Yahoo lowers daily prices before an ex-dividend date and leaves hourly
    ones as traded. For London shares it lists the dividend and mostly does
    not lower them: then the built day must not be lowered either."""
    traded = bars(end="2026-12-23")
    hours = new_york_hours(traded, *WEEK)
    hours.attrs["dividends"] = {"2026-12-22": 5.0}
    before = traded.index < day("2026-12-22")
    share = 1 - 5.0 / traded.loc[day("2026-12-21"), "close"]
    lowered = traded.copy()
    lowered.loc[before, sources.PRICES] *= share
    for daily in (lowered, traded):
        for hole in ("2026-12-18", "2026-12-21", "2026-12-22"):            # before it, and the ex-dividend date itself
            with clock(utc(12, 23, 23)), price_source(without(daily, hole), hours=hours):
                got = sources.get_bars("AAPL", "2026-01-01")
            assert np.isclose(got.loc[day(hole), "close"], daily.loc[day(hole), "close"]), hole


def test_hourly_downloads_list_the_dividends_paid_in_them():
    raw = hourly("2026-12-18", "America/New_York", (727.0, 727.5)).rename(columns=str.title)
    raw["Dividends"] = [2.337, 0.0]
    with mock.patch("yfinance.download", return_value=raw) as download:
        got = sources._fetch_yfinance("SPY", "2026-12-10", "2026-12-24", "1Hour")
    assert download.call_args.kwargs["actions"] is True
    assert list(got.columns) == ["open", "high", "low", "close", "volume"]
    assert got.attrs["dividends"] == {"2026-12-18": 2.337}


def test_weekends_are_filled_only_for_what_trades_on_them():
    """Futures open on Sunday evening, and Yahoo counts that as Monday's session."""
    every_day, weekdays = bars(end="2026-12-22", every_day=True), bars(end="2026-12-22")
    hours = pd.concat([hourly(f"2026-12-{d}", "UTC", (100.0, 101.0)) for d in (18, 19, 20, 21, 22)])
    with clock(utc(12, 23, 12)), price_source(without(every_day, "2026-12-19"), hours=hours) as src:
        assert sources.get_bars("BTC-USD", "2026-01-01").index.equals(every_day.index)
        src["history"], src["asked_hours"] = weekdays, []
        assert sources.get_bars("ES=F", "2026-01-01").index.equals(weekdays.index)
        assert src["asked_hours"] == []


# ─── Asking again ───────────────────────────────────────────────────────
def test_a_close_the_source_has_not_published_yet_is_asked_for_again():
    """Without this, a download made a little too early would be kept until
    the next session: the next-morning delay again, by another road."""
    with clock(utc(12, 23, 9)) as time, price_source(bars(end="2026-12-22")) as src:   # 17:00, Yahoo is behind
        get = lambda: newest(sources.get_bars("0700.HK", "2026-01-01"))
        assert get() == date(2026, 12, 22)
        time["now"] = utc(12, 23, 9, 20)
        assert get() == date(2026, 12, 22) and len(src["asked"]) == 1      # too soon to ask again

        time["now"] = utc(12, 23, 9, 30)
        src["down"] = True
        assert get() == date(2026, 12, 22) and len(src["asked"]) == 2      # asked, failed: yesterday's stays
        time["now"] = utc(12, 23, 9, 40)
        assert get() == date(2026, 12, 22) and len(src["asked"]) == 2      # and the failure is not hammered

        time["now"] = utc(12, 23, 10)
        src["down"], src["history"] = False, bars(end="2026-12-23")
        assert get() == date(2026, 12, 23) and len(src["asked"]) == 3      # here it is
        time["now"] = utc(12, 23, 14)
        assert get() == date(2026, 12, 23) and len(src["asked"]) == 3      # and now it is kept


def test_a_holiday_costs_one_download_per_half_hour():
    """Friday 25 Dec has no session; the rules do not know that."""
    with clock(utc(12, 25, 9)) as time, price_source(bars(end="2026-12-24")) as src:
        for minute in (0, 10, 20):
            time["now"] = utc(12, 25, 9, minute)
            assert newest(sources.get_bars("0700.HK", "2026-01-01")) == date(2026, 12, 24)
        assert len(src["asked"]) == 1
        time["now"] = utc(12, 25, 9, 31)
        assert newest(sources.get_bars("0700.HK", "2026-01-01")) == date(2026, 12, 24)
        assert len(src["asked"]) == 2


# ─── VIX ────────────────────────────────────────────────────────────────
def vix_frame(*days: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex(days, tz="UTC", name="date")
    return pd.DataFrame({"vix_level": [float(pd.Timestamp(d).day) for d in days], "vix_change": 0.0}, index=idx)


def test_hong_kong_bars_get_the_previous_new_york_reading():
    """Hong Kong shuts 13 hours before New York: the same date's VIX does not exist yet."""
    readings = vix_frame("2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22")     # Thu, Fri, Mon, Tue
    hk_bars = pd.DatetimeIndex(["2026-12-18", "2026-12-21", "2026-12-22"], tz="UTC")
    with mock.patch.object(macro_src, "get_vix", lambda *a, **k: readings.copy()):
        hk = macro_src.vix_for("0700.HK", "2026-01-01", "2026-12-23")
        us = macro_src.vix_for("SPY", "2026-01-01", "2026-12-23")
    as_joined = lambda vix: vix.reindex(hk_bars, method="ffill")["vix_level"].tolist()   # ml.make_features' join
    assert as_joined(hk) == [17.0, 18.0, 21.0]      # Friday's bar: Thursday's. Monday's: Friday's. Tuesday's: Monday's
    assert as_joined(us) == [18.0, 21.0, 22.0]      # a New York bar: the same day's
    assert hk.index[-1] == pd.Timestamp("2026-12-22", tz="UTC")   # Tuesday's reading waits for Wednesday's bar


def test_vix_stops_at_the_last_finished_new_york_session():
    history = bars(end="2026-12-23")
    asked = []

    def download(start, end, quiet=False):
        asked.append(end)
        return history.copy()                       # today's part-made reading included

    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(macro_src, "_CACHE_DIR", Path(tmp)), \
            mock.patch.object(macro_src, "_download_vix", download), \
            clock(utc(12, 23, 15)) as time:         # 10:00 Wednesday in New York
        for _ in range(2):
            assert newest(macro_src.get_vix("2026-01-01", "2026-12-24")) == date(2026, 12, 22)
        assert asked == ["2026-12-23"]              # asked for finished sessions only, once
        time["now"] = utc(12, 23, 22, 5)            # 17:05
        assert newest(macro_src.get_vix("2026-01-01", "2026-12-24")) == date(2026, 12, 23)
        assert asked == ["2026-12-23", "2026-12-24"]


def test_a_day_yahoo_leaves_out_of_the_vix_is_built_too():
    full = bars(end="2026-12-23")
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(macro_src, "_CACHE_DIR", Path(tmp)), \
            clock(utc(12, 23, 23)), \
            price_source(without(full, "2026-12-22"), hours=new_york_hours(full, *WEEK)):
        vix = macro_src.get_vix("2026-01-01", "2026-12-24")
    assert vix.index.equals(full.index) and vix["vix_level"].tolist() == full["close"].tolist()
    assert np.isclose(vix["vix_change"].iloc[-1], full["close"].iloc[-1] / full["close"].iloc[-6] - 1)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"  ok    {name}")
            except Exception as e:  # noqa: BLE001 - report every failure, then exit non-zero
                failed += 1
                print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{'all passed' if not failed else f'{failed} failed'}")
    sys.exit(1 if failed else 0)
