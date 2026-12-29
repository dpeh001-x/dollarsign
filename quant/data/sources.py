"""OHLCV data sources: Alpaca + Polygon + yfinance, parquet-cached.

API keys are loaded via `config.get()` so they're never read from source
files or hardcoded. See quant/config.py for the loader.
"""
from __future__ import annotations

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


def _cache_path(symbol: str, start: str, end: str, timeframe: str) -> Path:
    safe = symbol.upper().replace("/", "_")
    return CACHE_DIR / f"{safe}_{timeframe}_{start}_{end}.parquet"


def _drop_unpriced(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that have no prices.

    Yahoo adds a row for the latest session before it has prices for it (only
    a volume). Such a row is not a bar: left in, the "latest close" is NaN.
    """
    if df.empty:
        return df
    return df.dropna(subset=["open", "high", "low", "close"])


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
    """Fallback: yfinance daily/hourly bars."""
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
    return df[["open", "high", "low", "close", "volume"]].astype(float)


# How far back hourly bars are read when a day's bar is built from them: far
# enough to compare a few earlier sessions' volume with the daily series.
HOURLY_LOOKBACK = timedelta(days=10)


def _fill_latest_from_hourly(symbol: str, daily: pd.DataFrame) -> pd.DataFrame:
    """Add the last finished session to Yahoo's daily bars when they lack it.

    Yahoo's daily series is often behind its own hourly one: for hours after a
    close the newest day can be a row with a volume and no prices, or not be
    there at all. The hourly bars of that day are complete by then, so the
    day's bar is put together from them: its close is the last hourly close
    (in Hong Kong that is the closing-auction price), its open, high and low
    come from regular hours, and its volume is an estimate. Yahoo's own bar
    takes its place with the next session's download, if Yahoo has it by then.
    """
    last = sessions.last_complete_session(symbol)
    day = pd.Timestamp(last, tz="UTC")
    priced = _drop_unpriced(daily)
    if priced.empty or day in priced.index:
        return daily
    try:
        hours = _drop_unpriced(_fetch_yfinance(
            symbol, (last - HOURLY_LOOKBACK).isoformat(), (last + timedelta(days=2)).isoformat(), "1Hour"))
    except Exception as e:
        logger.warning("%s: no hourly bars to build %s from: %s", symbol, last, e)
        return daily
    if hours.empty:
        return daily
    dates = hours.index.date                    # in the exchange's own time zone
    session = hours[dates == last]
    if session.empty:
        return daily                            # nothing traded that day: a holiday

    # Hourly volumes can leave out auctions and off-exchange trades and add up
    # to less than the day's. Scale by how much less on the sessions both
    # series have. (The volume on Yahoo's price-less row is not used: it has
    # been seen holding the next session's running total.)
    hourly = hours["volume"].groupby(dates).sum()
    hourly.index = pd.DatetimeIndex(hourly.index).tz_localize("UTC")
    ratio = (priced["volume"].reindex(hourly.index) / hourly.where(hourly > 0)).dropna()
    volume = float(session["volume"].sum()) * (float(ratio.median()) if len(ratio) else 1.0)

    bar = pd.DataFrame(
        {"open": session["open"].iloc[0], "high": session["high"].max(), "low": session["low"].min(),
         "close": session["close"].iloc[-1], "volume": volume},
        index=pd.DatetimeIndex([day], name=daily.index.name),
    )
    logger.info("%s: %s built from %d hourly bars", symbol, last, len(session))
    return pd.concat([priced, bar]).sort_index()


def yahoo_daily(symbol: str, start: str, end: str, fill_latest: bool) -> pd.DataFrame:
    """Yahoo's daily bars. With fill_latest, the last finished session is
    added from hourly bars when the daily series does not have it yet."""
    df = _fetch_yfinance(symbol, start, end, "1Day")
    return _fill_latest_from_hourly(symbol, df) if fill_latest else df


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

    Yahoo is often hours late with that session's daily bar, so it is built
    from Yahoo's hourly bars when missing (_fill_latest_from_hourly). If it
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
                df = yahoo_daily(symbol, start, end, fill_latest=up_to_date)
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
