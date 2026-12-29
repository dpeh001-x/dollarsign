"""OHLCV data sources: Alpaca + Polygon + yfinance, parquet-cached.

API keys are loaded via `config.get()` so they're never read from source
files or hardcoded. See quant/config.py for the loader.
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from data import polygon as polygon_src  # noqa: E402
from data import sessions  # noqa: E402

logger = logging.getLogger(__name__)

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

PRICES = ["open", "high", "low", "close"]


def _file_stem(symbol: str) -> str:
    return symbol.upper().replace("/", "_")


def _cache_path(symbol: str, start: str, end: str, timeframe: str) -> Path:
    return CACHE_DIR / f"{_file_stem(symbol)}_{timeframe}_{start}_{end}.parquet"


def _drop_unpriced(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that have no prices.

    Yahoo adds a row for the latest session before it has prices for it (only
    a volume). Such a row is not a bar: left in, the "latest close" is NaN.
    """
    if df.empty:
        return df
    return df.dropna(subset=PRICES)


def in_ns(df: pd.DataFrame) -> pd.DataFrame:
    """Give the index one time unit.

    A download and the file saved from it otherwise differ in it (seconds
    against milliseconds). Anything keyed on a frame's contents, such as the
    app's model cache, would take the two for different data and score the
    same prices twice.
    """
    if isinstance(df.index, pd.DatetimeIndex) and df.index.unit != "ns":
        df = df.set_axis(df.index.as_unit("ns"))
    return df


def _before(df: pd.DataFrame, end: str) -> pd.DataFrame:
    """Keep the bars dated before `end`.

    The sources disagree on `end`: Yahoo leaves that day out, Polygon includes
    it. Here it is always left out, whichever source answered.
    """
    if df.empty:
        return df
    stamps = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
    return df[stamps < pd.Timestamp(end, tz="UTC")]


def _fetch_alpaca(symbol: str, start: str, end: str, timeframe: str = "1Day") -> pd.DataFrame:
    """Pull bars from Alpaca's market data v2 API."""
    config.assert_configured("alpaca")
    key_id = config.get("ALPACA_API_KEY_ID", required=True)
    secret = config.get("ALPACA_API_SECRET_KEY", required=True)
    base_url = config.get("ALPACA_DATA_URL", default="https://data.alpaca.markets/v2")

    url = f"{base_url}/stocks/{symbol.upper()}/bars"
    headers = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}
    params: dict[str, str | int] = {
        "timeframe": timeframe,
        "start": start,
        "end": end,
        "limit": 10000,
        "adjustment": "all",
        "feed": "iex",  # free tier
    }

    all_bars: list[dict] = []
    next_token: str | None = None

    with httpx.Client(timeout=30.0, headers=headers) as client:
        while True:
            if next_token:
                params["page_token"] = next_token
            resp = client.get(url, params=params)
            if resp.status_code == 401:
                raise RuntimeError("Alpaca: 401 Unauthorized. Check ALPACA_API_KEY_ID/SECRET in .env.")
            resp.raise_for_status()
            payload = resp.json()
            all_bars.extend(payload.get("bars") or [])
            next_token = payload.get("next_page_token")
            if not next_token:
                break

    if not all_bars:
        return pd.DataFrame()

    df = pd.DataFrame(all_bars)
    df["timestamp"] = pd.to_datetime(df["t"], utc=True)
    df = df.rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df = df.set_index("timestamp")[["open", "high", "low", "close", "volume"]].astype(float)
    df.index.name = "date"
    return df


def _fetch_yfinance(symbol: str, start: str, end: str, timeframe: str = "1Day") -> pd.DataFrame:
    """Fallback: yfinance daily/hourly bars.

    Yahoo lowers daily prices for dividends paid since, but not hourly ones.
    An hourly frame lists the dividends that fall inside it in
    attrs["dividends"], as {ex-dividend date: amount}.
    """
    import yfinance as yf

    interval_map = {"1Day": "1d", "1Hour": "1h", "1Min": "1m"}
    interval = interval_map.get(timeframe, "1d")

    df = yf.download(
        symbol,
        start=start,
        end=end,
        interval=interval,
        progress=False,
        auto_adjust=True,
        actions=timeframe == "1Hour",
        threads=False,
    )
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [c.lower() for c in df.columns]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index.name = "date"
    out = df[["open", "high", "low", "close", "volume"]].astype(float)
    if "dividends" in df.columns:
        paid = df["dividends"][df["dividends"] > 0]
        out.attrs["dividends"] = {day.date().isoformat(): float(amount) for day, amount in paid.items()}
    return out


# How far back days missing from Yahoo's daily series are looked for, and hourly
# bars are read to build them from. Yahoo has been seen to leave a day out and
# add it within a week. The span also has to hold a few sessions both series
# have, to compare their volumes.
HOURLY_LOOKBACK = timedelta(days=10)


def _untraded_path(symbol: str) -> Path:
    return CACHE_DIR / f"{_file_stem(symbol)}_untraded.json"


def _untraded_days(symbol: str) -> set[str]:
    """Recent dates (YYYY-MM-DD) already found to have had no trading."""
    try:
        return set(json.loads(_untraded_path(symbol).read_text()))
    except (OSError, ValueError):       # none noted yet, or the file is being written
        return set()


def _missing_days(symbol: str, priced: pd.DataFrame, end: str) -> list[pd.Timestamp]:
    """Finished days of the last HOURLY_LOOKBACK, dated before `end`, that
    `priced` could be expected to have a bar for and does not. Exchange
    holidays are among them: the calendar is not known here."""
    last = sessions.last_complete_session(symbol)
    stop = pd.Timestamp(end, tz="UTC")
    # Futures and currencies count as round the clock but have no weekend bars.
    # Their hourly series does start on Sunday evening: that is not a session.
    weekends = sessions.market_for(symbol).weekends and bool((priced.index.day_of_week >= 5).any())
    return [day for day in pd.date_range(last - HOURLY_LOOKBACK, last, tz="UTC")
            if priced.index[0] < day < stop and day not in priced.index
            and (weekends or day.day_of_week < 5)]


def _match_dividends(built: pd.DataFrame, priced: pd.DataFrame, dividends: dict[str, float]) -> pd.DataFrame:
    """Lower the prices in `built` for dividends the way the daily series is.

    Without this a day built from before an ex-dividend date would stand above
    its neighbours by the dividend. Yahoo does not always lower its daily
    prices by the dividend it lists (for London shares it mostly does not), so
    each one is applied only if the days both series have show that Yahoo did.
    """
    built, unadjusted = built.copy(), built["close"]
    for ex_day, paid in sorted(dividends.items(), reverse=True):
        before = built.index < pd.Timestamp(ex_day, tz="UTC")
        if not before.any():
            continue
        lowered = 1 - paid / unadjusted[before].iloc[-1]
        seen = (priced["close"].reindex(built.index) / built["close"])[before].median()
        if abs(seen - lowered) < abs(seen - 1):
            built.loc[before, PRICES] *= lowered
    return built


def _fill_from_hourly(symbol: str, daily: pd.DataFrame, end: str) -> pd.DataFrame:
    """Add the recent finished sessions that Yahoo's daily bars lack.

    Yahoo's daily series is often behind its own hourly one: for hours after a
    close the newest day can be a row with a volume and no prices, or not be
    there at all, and a day can stay left out after later ones have come in.
    The hourly bars of that day are complete by then, so the day's bar is put
    together from them: its close is the last hourly close (in Hong Kong that
    is the closing-auction price), its open, high and low come from regular
    hours, and its volume is an estimate. Yahoo's own bar takes its place with
    the next session's download, if Yahoo has it by then.

    Hourly bars are only downloaded when a day is missing. A holiday looks the
    same until they have been read, so a day they show nothing for is noted in
    a small file and not looked up again: a holiday costs each symbol one
    extra download, not one per session for as long as it is in the window.
    """
    priced = _drop_unpriced(daily)
    if priced.empty:
        return priced
    untraded = _untraded_days(symbol)
    missing = [day for day in _missing_days(symbol, priced, end) if day.date().isoformat() not in untraded]
    if not missing:
        return priced

    last = sessions.last_complete_session(symbol)
    first = last - HOURLY_LOOKBACK
    names = ", ".join(day.date().isoformat() for day in missing)
    try:
        hours = _drop_unpriced(_fetch_yfinance(
            symbol, first.isoformat(), (last + timedelta(days=2)).isoformat(), "1Hour"))
    except Exception as e:
        logger.warning("%s: no hourly bars to build %s from: %s", symbol, names, e)
        return priced
    if hours.empty:
        return priced
    days = pd.DatetimeIndex(hours.index.date).tz_localize("UTC")     # dates in the exchange's own time zone
    built = hours.groupby(days).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})

    # No hourly bars on a day, and some on a later one: nothing traded that day.
    closed = {day.date().isoformat() for day in missing if day not in built.index and day < built.index[-1]}
    if closed:
        recent = {day for day in untraded if day >= first.isoformat()}
        _untraded_path(symbol).write_text(json.dumps(sorted(recent | closed)))

    # Hourly volumes can leave out auctions and off-exchange trades and add up
    # to less than the day's. Scale by how much less on the sessions both
    # series have. (The volume on Yahoo's price-less row is not used: it has
    # been seen holding the next session's running total.)
    ratio = (priced["volume"].reindex(built.index) / built["volume"].where(built["volume"] > 0)).dropna()
    built["volume"] *= float(ratio.median()) if len(ratio) else 1.0
    built = _match_dividends(built, priced, hours.attrs.get("dividends", {}))

    bars = built[built.index.isin(missing)]
    if bars.empty:
        return priced
    logger.info("%s: built from hourly bars: %s", symbol, ", ".join(str(day.date()) for day in bars.index))
    return pd.concat([priced, bars]).sort_index().rename_axis(priced.index.name)


def yahoo_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Yahoo's daily bars, with recent finished sessions it left out added
    from its hourly bars."""
    return _fill_from_hourly(symbol, _fetch_yfinance(symbol, start, end, "1Day"), end)


SOURCE_ORDER_AUTO = ("alpaca", "polygon", "yfinance")

# Non-US exchange suffixes (and ^index tickers) that Alpaca/Polygon don't
# carry — route these straight to yfinance instead of failing through the chain.
YFINANCE_ONLY_SUFFIXES = (".HK", ".SI", ".SS", ".SZ", ".T", ".L", ".AX", ".TO", ".NS")


def get_bars(
    symbol: str,
    start: str,
    end: str | None = None,
    timeframe: str = "1Day",
    use_cache: bool = True,
    prefer: str = "auto",  # "auto" | "alpaca" | "polygon" | "yfinance"
) -> pd.DataFrame:
    """Get OHLCV bars. Tries Alpaca -> Polygon -> yfinance in auto mode.

    `prefer` values other than "auto" force a specific source (raises if its
    keys aren't configured). `start`/`end` are YYYY-MM-DD strings, and the
    `end` day itself is left out.

    Daily bars stop at the symbol's last finished session (data/sessions.py),
    whatever `end` asks for: a session still trading has no bar yet. The
    cache file is named by that clamped `end`, so a new file, and a new
    download, starts when the next session finishes.

    Yahoo is often hours late with that session's daily bar, and at times
    leaves out an earlier one, so a recent session that is missing is built
    from Yahoo's hourly bars (_fill_from_hourly). If the last finished session
    cannot be had either way, the download is repeated every
    sessions.RETRY_AFTER until it can; the file is used in between, and
    whenever the repeat fails.
    """
    daily = timeframe == "1Day"
    up_to_date = False            # the window runs up to the newest finished session
    if daily:
        latest = sessions.bars_end(symbol)
        up_to_date = end is None or end >= latest
        end = latest if up_to_date else end
    elif end is None:
        end = sessions.now_utc().date().isoformat()

    def finished(bars: pd.DataFrame) -> pd.DataFrame:
        bars = _drop_unpriced(bars)
        return in_ns(_before(bars, end) if daily else bars)

    cache_file = _cache_path(symbol, start, end, timeframe)
    cached: pd.DataFrame | None = None
    if use_cache and cache_file.exists():
        cached = finished(pd.read_parquet(cache_file))
        newest = None if cached.empty else cached.index[-1].date()
        waiting = up_to_date and sessions.is_late(symbol, newest)
        if not (waiting and sessions.fetched_ago(cache_file) >= sessions.RETRY_AFTER):
            logger.info("Cache hit: %s", cache_file.name)
            return cached
        logger.info("%s lacks the last finished session: downloading again", cache_file.name)

    if prefer == "auto":
        sym_u = symbol.upper()
        if sym_u.endswith(YFINANCE_ONLY_SUFFIXES) or sym_u.startswith("^"):
            candidates = ("yfinance",)
        else:
            candidates = SOURCE_ORDER_AUTO
    else:
        candidates = (prefer,)

    df = pd.DataFrame()
    source_used = None
    last_error: Exception | None = None

    for src in candidates:
        try:
            if src == "alpaca":
                if not config.PROVIDERS["alpaca"].is_configured():
                    if prefer == "auto":
                        continue
                    raise RuntimeError("Alpaca not configured")
                df = _fetch_alpaca(symbol, start, end, timeframe)
            elif src == "polygon":
                if not config.PROVIDERS["polygon"].is_configured():
                    if prefer == "auto":
                        continue
                    raise RuntimeError("Polygon not configured")
                df = polygon_src.fetch_bars(symbol, start, end, timeframe)
            elif src == "yfinance" and daily:
                df = yahoo_daily(symbol, start, end)
            elif src == "yfinance":
                df = _fetch_yfinance(symbol, start, end, timeframe)
            else:
                raise ValueError(f"Unknown source: {src}")

            df = finished(df)
            if not df.empty:
                source_used = src
                break
        except Exception as e:
            last_error = e
            logger.warning("%s fetch failed: %s", src, e)
            if prefer != "auto" and cached is None:
                raise

    if df.empty:
        if cached is None:
            raise RuntimeError(f"No data returned for {symbol} from any source. Last error: {last_error}")
        sessions.mark_fetched(cache_file)      # keep what there is, ask again later
        return cached

    df.attrs["source"] = source_used
    df.attrs["symbol"] = symbol.upper()

    if use_cache:
        df.to_parquet(cache_file)
        sessions.mark_fetched(cache_file)

    logger.info("Loaded %d bars for %s from %s", len(df), symbol, source_used)
    return df
