"""Which daily bar is finished: closing times per market.

A daily bar is only worth having once its session is over. Before that its
close is still moving and its volume is partial, and the per-day cache file
would keep that half-made bar until the next session.

`last_complete_session(symbol)` is the newest session date whose bar can be
trusted. It follows each market's own closing time, so a Hong Kong close shows
up that afternoon and a New York close that evening, not at midnight UTC.

Markets not listed here, and anything that trades round the clock, fall back
to "the UTC day is over". That is always safe, because every exchange has
closed its session for a given date by the time that date ends in UTC. For
them the close still arrives after midnight UTC, as it did for every symbol
before this module existed.

Exchange holidays and half-days are not modelled. Neither can let an
unfinished bar through: a holiday has no bar, and a half-day closes early.

A source can also be late with a bar. `is_late` spots a download that lacks
the last finished session, and `fetched_ago` says how long ago it was made,
so the caller can ask again instead of keeping the gap until the next session.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone, tzinfo
from pathlib import Path
from zoneinfo import ZoneInfo

# Wait this long after a session ends before taking its bar as final. It
# covers closing auctions that run late and Yahoo's 15-minute delay on Hong Kong.
SETTLE = timedelta(minutes=45)

# A download that lacks the last finished session is repeated this often.
# On an exchange holiday there is no such bar, so this is also the most a
# symbol is downloaded on a day without trading.
RETRY_AFTER = timedelta(minutes=30)


@dataclass(frozen=True)
class Market:
    name: str
    tz: tzinfo
    close: time | None        # end of the session, local time; None = the session is the whole local day
    weekends: bool = False    # has sessions on Saturday and Sunday
    vix_lag_days: int = 0     # see vix_lag_days below


US = Market("US", ZoneInfo("America/New_York"), time(16, 15))               # shares 16:00, VIX 16:15
HONG_KONG = Market("Hong Kong", ZoneInfo("Asia/Hong_Kong"), time(16, 10),   # closing auction ends by 16:10
                   vix_lag_days=1)
OTHER_EXCHANGE = Market("Other exchange", timezone.utc, None)               # the safe fallback, weekdays
ROUND_THE_CLOCK = Market("Round the clock", timezone.utc, None, weekends=True)   # crypto: Yahoo's bar is the UTC day

US_INDEXES = {"^VIX", "^GSPC", "^DJI", "^IXIC", "^NDX", "^RUT"}
HONG_KONG_INDEXES = {"^HSI", "^HSCE"}


def now_utc() -> datetime:
    """The clock every session decision reads. Tests replace it."""
    return datetime.now(timezone.utc)


def market_for(symbol: str) -> Market:
    s = symbol.upper()
    if s.startswith("^"):
        return US if s in US_INDEXES else HONG_KONG if s in HONG_KONG_INDEXES else OTHER_EXCHANGE
    if s.endswith(".HK"):
        return HONG_KONG
    if "." in s:
        return OTHER_EXCHANGE     # 0000.L, 0000.T, ...: closing time not known here
    head, _, tail = s.rpartition("-")
    if (head and len(tail) >= 3) or any(mark in s for mark in "=/:") or len(s) > 5:
        # A pair (BTC-USD, BTC/USD, X:BTCUSD, BTCUSD), FX or a future. A share
        # class (BRK-B) has one letter after the dash; US tickers have at most five.
        return ROUND_THE_CLOCK
    return US


def last_complete_session(symbol: str, now: datetime | None = None) -> date:
    """The newest session date whose daily bar is final for this symbol."""
    market = market_for(symbol)
    local = (now or now_utc()).astimezone(market.tz) - SETTLE
    day = local.date()
    if market.close is None or local.time() < market.close:
        day -= timedelta(days=1)
    if not market.weekends:
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    return day


def bars_end(symbol: str, now: datetime | None = None) -> str:
    """The `end` date to ask a data source for: the day after the last
    complete session, because sources treat `end` as exclusive."""
    return (last_complete_session(symbol, now) + timedelta(days=1)).isoformat()


def is_late(symbol: str, newest_bar: date | None) -> bool:
    """True when data ending at `newest_bar` lacks the symbol's last finished
    session: the source has not published it yet, or it was a holiday."""
    return newest_bar is None or newest_bar < last_complete_session(symbol)


def mark_fetched(path: Path) -> None:
    """Stamp a cache file with the time on now_utc, for fetched_ago to read."""
    stamp = now_utc().timestamp()
    os.utime(path, (stamp, stamp))


def fetched_ago(path: Path) -> timedelta:
    return now_utc() - datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)


def vix_lag_days(symbol: str) -> int:
    """How many days back the VIX reading for one of this symbol's bars lies.

    VIX closes with New York. A market that closes earlier in the day cannot
    know that day's VIX at its own close: for a Hong Kong bar the newest
    reading is the previous US session's. Using the same date's would hand
    the model a number from 13 hours in the future.
    """
    return market_for(symbol).vix_lag_days
