"""Offline tests for data/earnings.py: which session reacts to an earnings
announcement, and what a lookup that finds nothing or fails gives.

Run:
    python test_earnings.py        (or: pytest test_earnings.py)
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import earnings


def at(*times: str, tz: str = "America/New_York") -> pd.DatetimeIndex:
    return pd.DatetimeIndex(times).tz_localize(tz).tz_convert("UTC")


def weekdays(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="B", tz="UTC")


def yahoo_says(answer):
    """yfinance.Ticker whose earnings table is `answer`, or that raises it."""
    def lookup(limit):
        if isinstance(answer, Exception):
            raise answer
        return answer
    return mock.patch("yfinance.Ticker", lambda symbol: SimpleNamespace(get_earnings_dates=lookup))


def test_the_session_that_reacts_follows_the_time_of_day():
    bars = weekdays("2026-10-01", "2026-12-28")
    past = lambda symbol, *times, **k: [d.date() for d in earnings.past_sessions(symbol, at(*times, **k), bars)]
    assert past("AAPL", "2026-10-29 16:00") == [date(2026, 10, 30)]           # after the close: the next day
    assert past("JPM", "2026-10-13 06:00") == [date(2026, 10, 13)]            # before the open: the same day
    assert past("AAPL", "2026-10-30 16:30") == [date(2026, 11, 2)]            # after a Friday's close: Monday
    # Yahoo gives New York time for Hong Kong too: 03:00 there is 16:00 in Hong Kong, 00:00 is 13:00.
    assert past("0700.HK", "2026-11-18 03:00") == [date(2026, 11, 19)]
    assert past("0005.HK", "2026-10-27 00:00") == [date(2026, 10, 27)]
    # Tokyo, whose closing time the app does not know: the date there, not New York's.
    assert past("7203.T", "2026-11-04 23:00") == [date(2026, 11, 5)]


def test_only_known_moves_count_as_past():
    bars = weekdays("2026-10-01", "2026-12-28")
    times = at("2026-07-30 16:00", "2026-10-01 08:00", "2026-10-29 16:00", "2026-12-28 16:00", "2027-01-28 16:00")
    # Before the history, on its first bar (no move to measure), and still to come: all left out.
    assert [d.date() for d in earnings.past_sessions("AAPL", times, bars)] == [date(2026, 10, 30)]
    assert len(earnings.past_sessions("AAPL", at(), bars)) == 0


def test_coming_announcements_are_counted_in_sessions():
    last, ahead = pd.Timestamp("2026-12-28", tz="UTC"), weekdays("2026-12-29", "2027-02-08")      # 30 sessions
    coming = lambda *times: earnings.coming_sessions("AAPL", at(*times), last, ahead)
    assert len(ahead) == 30
    assert coming("2026-12-28 16:00") == {1: date(2026, 12, 28)}              # tonight: the next session, told by today's date
    assert coming("2026-12-29 08:00") == {1: date(2026, 12, 29)}
    assert coming("2027-01-28 16:00") == {24: date(2027, 1, 28)}
    assert ahead[24 - 1].date() == date(2027, 1, 29)
    assert coming("2026-10-29 16:00", "2026-12-28 08:00") == {}               # in the last bar already
    assert coming("2027-02-08 08:00") == {30: date(2027, 2, 8)}
    assert coming("2027-02-08 16:00") == {} == coming()                       # its reaction is past the range


def test_what_reports_no_earnings_is_not_looked_up():
    assert [s for s in ("AAPL", "BRK-B", "0700.HK", "VOD.L", "^VIX", "^HSI", "BTC-USD", "EURUSD=X", "ES=F")
            if earnings.reports_earnings(s)] == ["AAPL", "BRK-B", "0700.HK", "VOD.L"]


def test_no_dates_and_no_answer_are_told_apart():
    table = pd.DataFrame({"EPS Estimate": [2.9, 2.0, 2.0]},
                         index=pd.DatetimeIndex(["2027-01-28 16:00", "2026-10-29 16:00", "2026-10-29 16:00"], tz="America/New_York"))
    with yahoo_says(table):
        assert earnings.get_earnings_times("AAPL").equals(at("2026-10-29 16:00", "2027-01-28 16:00"))   # oldest first, once each
    for nothing in (None, table.iloc[:0]):                                    # a fund, say
        with yahoo_says(nothing):
            assert len(earnings.get_earnings_times("SPY")) == 0
    no_time_zone = table.set_axis(table.index.tz_localize(None))              # nothing to place the announcement by
    for failure in (RuntimeError("Too Many Requests"), no_time_zone):
        with yahoo_says(failure):
            assert earnings.get_earnings_times("AAPL") is None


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
