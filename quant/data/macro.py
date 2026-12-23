"""Macro overlay data: VIX fear gauge, fetched from yfinance and parquet-cached.

`get_vix(start, end)` returns a daily DataFrame aligned to trading dates with:
  - vix_level : VIX close (implied vol of S&P 500 options)
  - vix_change: 5-day pct change in VIX (regime shift signal)

The cache key includes the date range so stale entries are avoided.

`vix_for(symbol, start, end)` is the same frame dated by when each of that
symbol's bars could have known the reading (see sessions.vix_lag_days).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data import sessions  # noqa: E402
from data import sources  # noqa: E402

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
_CACHE_DIR.mkdir(exist_ok=True)


def get_vix(start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """Return daily VIX DataFrame with vix_level and vix_change columns.

    Index is DatetimIndex (UTC). Dates without VIX (weekends / holidays) are
    dropped — callers should left-join on their own price index and ffill.

    The `end` day is left out, and the frame stops at the last finished US
    session whatever `end` asks for, so the cache file never holds a reading
    that was still moving when it was fetched. A download that lacks that
    session is repeated every sessions.RETRY_AFTER, as for prices.
    """
    latest = sessions.bars_end("^VIX")
    up_to_date = end >= latest
    end = min(end, latest)
    cache_file = _CACHE_DIR / f"VIX_{start}_{end}.parquet"
    cached: pd.DataFrame | None = None
    if use_cache and cache_file.exists():
        cached = sources.in_ns(pd.read_parquet(cache_file))
        newest = None if cached.empty else cached.index[-1].date()
        waiting = up_to_date and sessions.is_late("^VIX", newest)
        if not (waiting and sessions.fetched_ago(cache_file) >= sessions.RETRY_AFTER):
            logger.info("Cache hit: %s", cache_file.name)
            return cached

    raw = _download_vix(start, end, fill_latest=up_to_date, quiet=cached is not None)
    if raw.empty:
        if cached is not None:
            sessions.mark_fetched(cache_file)      # keep what there is, ask again later
            return cached
        logger.warning("VIX download returned empty for %s–%s", start, end)
        return pd.DataFrame(columns=["vix_level", "vix_change"])

    out = pd.DataFrame(index=raw.index)
    out["vix_level"] = raw["close"]
    out["vix_change"] = raw["close"].pct_change(5)

    out = out.dropna(subset=["vix_level"])
    out = sources.in_ns(out[out.index < pd.Timestamp(end, tz="UTC")])

    if use_cache:
        out.to_parquet(cache_file)
        sessions.mark_fetched(cache_file)
    return out


def _download_vix(start: str, end: str, fill_latest: bool = False, quiet: bool = False) -> pd.DataFrame:
    """Yahoo's daily ^VIX, dated in UTC. With quiet=True a failed download is an empty frame."""
    try:
        return sources.yahoo_daily("^VIX", start, end, fill_latest=fill_latest)
    except Exception as e:
        if not quiet:
            raise
        logger.warning("VIX download failed: %s", e)
        return pd.DataFrame()


def vix_for(symbol: str, start: str, end: str, use_cache: bool = True) -> pd.DataFrame:
    """get_vix, with each reading dated to the first day `symbol` could use it.

    For a market that closes before New York (Hong Kong), a bar gets the
    previous US session's reading: the dates are moved forward by the lag, and
    the caller's forward-fill then carries Friday's reading to Monday's bar.

    Readings dated at or after `end` are left out: no bar in the window can
    use them yet, and without them the frame does not change (and nothing is
    rescored) when New York closes between two of the symbol's sessions.
    """
    vix = get_vix(start, end, use_cache=use_cache)
    lag = sessions.vix_lag_days(symbol)
    if lag and not vix.empty:
        vix = vix.set_axis(vix.index + pd.Timedelta(days=lag))
        vix = vix[vix.index < pd.Timestamp(end, tz="UTC")]
    return vix
