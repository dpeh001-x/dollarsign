"""When a company reports earnings, and which trading session reacts to it.

Yahoo lists a company's past earnings announcements and, usually, the next
one. A future date is often Yahoo's estimate until the company confirms it, so
it can still move by some days.

An announcement after the close moves the price in the next session, one
before or during trading in the same one. `past_sessions` and `coming_sessions`
make that step, so the rest of the app only deals with sessions.
"""
from __future__ import annotations

import logging
from datetime import date, time

import pandas as pd

from data import sessions

logger = logging.getLogger(__name__)

# From this local time on, an announcement moves the next session. New York
# closes at 16:00, which is also the time Yahoo gives for most US reports
# that follow the close; Hong Kong's closing auction ends by 16:10.
AFTER_CLOSE = time(16, 0)

# Rows asked for: the past ones the price range is sized on
# (forecast.EARNINGS_DAYS) and the few still to come.
LOOKUP_ROWS = 20


def reports_earnings(symbol: str) -> bool:
    """False for indexes, currencies, futures and crypto. (Funds do not report
    either, but their symbols look like shares: Yahoo lists no dates for them.)"""
    return not symbol.startswith("^") and sessions.market_for(symbol) is not sessions.ROUND_THE_CLOCK


def get_earnings_times(symbol: str) -> pd.DatetimeIndex | None:
    """Times of the symbol's earnings announcements, past and coming, oldest
    first. Empty when Yahoo lists none, None when the lookup failed."""
    try:
        import yfinance as yf
        table = yf.Ticker(symbol).get_earnings_dates(limit=LOOKUP_ROWS)
        if table is None or table.empty:
            return pd.DatetimeIndex([], tz="UTC")
        return pd.DatetimeIndex(table.index.dropna().unique()).tz_convert("UTC").sort_values()
    except Exception as e:
        logger.warning("earnings dates lookup failed for %s: %s", symbol, e)
        return None


def _local(symbol: str, times: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(announced, reacts): each announcement's date at the exchange, and the
    first date whose session can react to it. Both are midnight UTC, as bars are.

    Where the closing time is not known (sessions.OTHER_EXCHANGE) the reaction
    is taken to be on the same date.
    """
    market = sessions.market_for(symbol)
    local = times.tz_convert(market.tz)
    announced = local.tz_localize(None).normalize().tz_localize("UTC")
    late = [market.close is not None and t >= AFTER_CLOSE for t in local.time]
    return announced, announced + pd.to_timedelta(pd.Series(late, dtype="int64").to_numpy(), unit="D")


def past_sessions(symbol: str, times: pd.DatetimeIndex, bars: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The bars that reacted to an announcement. The first bar is left out: its
    move is not known."""
    _, reacts = _local(symbol, times)
    at = {bars.searchsorted(day) for day in reacts}
    return bars[sorted(i for i in at if 0 < i < len(bars))]


def coming_sessions(
    symbol: str, times: pd.DatetimeIndex, last_bar: pd.Timestamp, ahead: pd.DatetimeIndex,
) -> dict[int, date]:
    """{sessions ahead: announcement date} for the announcements that the
    sessions in `ahead` will react to. `ahead` lists the dates of the sessions
    after `last_bar`; the first one is 1 session ahead."""
    announced, reacts = _local(symbol, times)
    out: dict[int, date] = {}
    for told, day in zip(announced, reacts):
        i = ahead.searchsorted(day)
        if day > last_bar and i < len(ahead):
            out.setdefault(int(i) + 1, told.date())
    return out
