"""Low-risk stock screener — which stocks have been steadiest, and are they sensibly priced?

Where screener.py asks "what will move over the next 10 days?", this module
asks a slower question: "which stocks in an index have hurt their holders the
least, and am I overpaying for that safety today?" Pure price history plus a
P/E check — no ML.

For every stock in the index (S&P 500 or Hang Seng), over the last five years:

  Risk score (0 = safest, 1 = riskiest) — the average percentile rank of
    * volatility         how much the price swings day to day (3y)
    * downside deviation the same, counting only the down days (3y)
    * beta               how much it moves when the index moves (3y)
    * downside capture   how much of the index's down days it takes (3y)
    * worst drop         biggest peak-to-trough fall (5y)
    * worst month        worst calendar-month return (5y)

  Sell-off test — each time the index itself fell `selloff_threshold` or more
  from a record high, how did the stock do from that high to that low?

  Quality gate — a stock is only short-listed if it passes all of:
    * risk score among the safest quarter of the index
    * returned at least 4%/yr over both 3 and 5 years   (not a slow bleed)
    * no more than 5% below its 200-day average          (not a falling knife)
    * fell less than the index in at least 80% of the sell-offs

  Valuation — the lower of trailing and forward P/E; 22x or more is "Pricey".
  A safe business is still a poor purchase once everyone has piled into it.

Constituent lists live in universes/*.csv (snapshots of Wikipedia's "List of
S&P 500 companies" and "Hang Seng Index" pages, taken 2026-12-23). Delisted
symbols drop out on their own; recent index additions are missed until the
CSV is refreshed.

CLI:
    python lowrisk.py --market us
    python lowrisk.py --market hk --no-cache
"""
from __future__ import annotations

import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

UNIVERSE_DIR = Path(__file__).resolve().parent / "universes"
CACHE_DIR = Path(__file__).resolve().parent / "cache"

TRADING_DAYS = 252
MIN_HISTORY_DAYS = 3 * TRADING_DAYS - 10   # need ~3 years of prices to be ranked
MAX_STALE_DAYS = 10                        # last price older than this = delisted/suspended

# Quality gate
GATE_SAFEST_FRACTION = 0.25   # risk rank within the safest quarter of the index
GATE_MIN_CAGR = 0.04          # annualised total return over both 3y and 5y
GATE_MIN_VS_MA200 = -0.05     # price vs its own 200-day average
GATE_MIN_SELLOFF_WINS = 0.80  # share of index sell-offs in which it fell less than the index

# Valuation + short-list shape. PRICEY_PE is a judgment call: roughly where a
# defensive stock stops being "paying up for quality" and starts being crowded.
PRICEY_PE = 22.0
VALUATION_POOL = 45      # fetch P/E for this many of the safest gate-passers
MAX_PER_SECTOR = 3       # so the fair-priced list is not fifteen utilities
FAIR_LIST_SIZE = 12
PRICEY_LIST_SIZE = 8

FAIR, PRICEY, UNKNOWN = "Fair", "Pricey", "—"

GATE_NOTES = {
    "risk": "not among the safest quarter",
    "return": "weak 3–5 year return",
    "trend": "below its 200-day average",
    "selloffs": "fell with the market in sell-offs",
}


@dataclass(frozen=True)
class Market:
    key: str
    label: str
    universe_file: str
    benchmark: str            # index tracker used for beta and sell-off dates
    benchmark_name: str
    currency: str
    selloff_threshold: float  # an index fall this deep counts as a sell-off


MARKETS: dict[str, Market] = {
    "us": Market("us", "US · S&P 500", "sp500.csv", "SPY", "S&P 500", "$", 0.08),
    "hk": Market("hk", "Hong Kong · Hang Seng", "hsi.csv", "2800.HK", "Hang Seng", "HK$", 0.10),
}


@dataclass
class Selloff:
    peak: str                 # ISO date of the record high
    trough: str               # ISO date of the low that followed
    depth: float              # index return peak -> trough, e.g. -0.245
    recovered: str | None     # ISO date the high was regained; None = still under water


@dataclass
class LowRiskScreen:
    market: str
    as_of: str                # date of the latest price used
    table: pd.DataFrame       # one row per ranked stock, index = symbol, sorted safest first
    benchmark: dict           # the same metrics for the index tracker
    median: dict              # the median stock in the index, for comparison
    selloffs: list[Selloff] = field(default_factory=list)
    fair: list[str] = field(default_factory=list)     # short list: low risk at a fair price
    pricey: list[str] = field(default_factory=list)   # short list: low risk but expensive
    unpriced: list[str] = field(default_factory=list) # safe enough to list, but Yahoo has no P/E
    pending: list[str] = field(default_factory=list)  # P/E lookup failed; retried on the next call


# ─── Universe ───────────────────────────────────────────────────────────
def load_universe(market: Market) -> pd.DataFrame:
    """symbol / name / sector for every constituent of the market's index."""
    df = pd.read_csv(UNIVERSE_DIR / market.universe_file, dtype=str).fillna("")
    return df.drop_duplicates("symbol").set_index("symbol")


# ─── Prices ─────────────────────────────────────────────────────────────
def _download_batch(batch: list[str], period: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        batch, period=period, interval="1d", auto_adjust=False, actions=True,
        progress=False, threads=True, group_by="ticker",
    )
    out: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return out
    if not isinstance(raw.columns, pd.MultiIndex):  # single-symbol batch on older yfinance
        raw = pd.concat({batch[0]: raw}, axis=1)
    have = set(raw.columns.get_level_values(0))
    for sym in batch:
        if sym not in have:
            continue
        d = raw[sym]
        if "Close" not in d.columns:
            continue
        d = d.dropna(subset=["Close"])
        if len(d) < 50:
            continue
        idx = pd.DatetimeIndex(d.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)  # keep the exchange's own calendar date
        frame = pd.DataFrame({
            "adj": (d["Adj Close"] if "Adj Close" in d.columns else d["Close"]).to_numpy(dtype=float),
            "close": d["Close"].to_numpy(dtype=float),
            "div": (d["Dividends"].fillna(0.0) if "Dividends" in d.columns else pd.Series(0.0, index=d.index)).to_numpy(dtype=float),
        }, index=idx.normalize())
        out[sym] = frame[~frame.index.duplicated(keep="last")]
    return out


def fetch_prices(
    symbols: list[str], period: str = "5y", batch_size: int = 40, attempts: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Daily (adjusted close, close, dividends) as wide frames, one column per symbol.

    Batched through yfinance — one request per ~40 symbols instead of one per
    symbol, so an index of 500 takes well under a minute.
    """
    frames: dict[str, pd.DataFrame] = {}
    todo = list(dict.fromkeys(symbols))
    for attempt in range(attempts):
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            try:
                frames.update(_download_batch(batch, period))
            except Exception as e:  # network hiccup: the retry pass picks these up
                logger.warning("price batch %d-%d failed: %s", i, i + len(batch), e)
            time.sleep(0.5)
        todo = [s for s in todo if s not in frames]
        if not todo:
            break
        time.sleep(3 * (attempt + 1))
    if todo:
        logger.warning("no price data for %d symbols: %s", len(todo), ", ".join(todo[:20]))
    if not frames:
        raise RuntimeError("Could not download any price data (Yahoo Finance unreachable or rate-limited).")

    def wide(col: str) -> pd.DataFrame:
        return pd.DataFrame({s: f[col] for s, f in frames.items()}).sort_index()

    return wide("adj"), wide("close"), wide("div").fillna(0.0)


# ─── Risk metrics ───────────────────────────────────────────────────────
def find_selloffs(bench: pd.Series, threshold: float) -> list[Selloff]:
    """Falls of at least `threshold` in the benchmark, measured high to low.

    An episode runs from a record high to the lowest point reached before that
    high is regained. A fall still in progress at the end of the series counts.
    """
    s = bench.dropna()
    if s.empty:
        return []
    iso = lambda d: pd.Timestamp(d).date().isoformat()
    out: list[Selloff] = []
    peak_date, peak = s.index[0], float(s.iloc[0])
    trough_date, trough = peak_date, peak
    for d, v in s.items():
        v = float(v)
        if v >= peak:
            if trough / peak - 1 <= -threshold:
                out.append(Selloff(iso(peak_date), iso(trough_date), trough / peak - 1, iso(d)))
            peak_date, peak = d, v
            trough_date, trough = d, v
        elif v < trough:
            trough_date, trough = d, v
    if trough / peak - 1 <= -threshold:
        out.append(Selloff(iso(peak_date), iso(trough_date), trough / peak - 1, None))
    return out


def _max_drawdown(prices: pd.Series) -> float:
    return float((prices / prices.cummax() - 1).min())


def compute_metrics(
    adj: pd.DataFrame, close: pd.DataFrame, div: pd.DataFrame,
    benchmark: str, selloff_threshold: float,
) -> tuple[pd.DataFrame, list[Selloff]]:
    """Per-symbol risk statistics (benchmark row included) and the index sell-offs."""
    if benchmark not in adj.columns or adj[benchmark].dropna().empty:
        raise RuntimeError(f"No price data for the benchmark {benchmark}.")
    # The newest bar can arrive half-filled; trust only dates the benchmark has closed.
    last_date = adj[benchmark].dropna().index[-1]
    adj, close, div = adj.loc[:last_date], close.loc[:last_date], div.loc[:last_date]
    ret = np.log(adj).diff()
    bench_ret = ret[benchmark]
    td = TRADING_DAYS

    # Trailing dividends over a calendar year. Counting 252 trading rows instead
    # can reach back one day too far and catch a fifth quarterly payment.
    div_12m = div.loc[div.index > last_date - pd.Timedelta(days=365)].sum()

    selloffs = find_selloffs(adj[benchmark], selloff_threshold)
    filled = adj.ffill()
    episode_ret = pd.DataFrame({
        i: filled.loc[pd.Timestamp(e.trough)] / filled.loc[pd.Timestamp(e.peak)] - 1
        for i, e in enumerate(selloffs)
    })  # rows = symbols, columns = episodes; NaN where the stock was not yet listed

    rows: dict[str, dict] = {}
    for sym in adj.columns:
        a = adj[sym].dropna()
        if len(a) < MIN_HISTORY_DAYS or (last_date - a.index[-1]).days > MAX_STALE_DAYS:
            continue
        r3 = ret[sym].dropna().iloc[-3 * td:]
        m3 = bench_ret.reindex(r3.index)
        ok = m3.notna()
        r3v, m3v = r3[ok], m3[ok]
        down = m3v < 0
        var = float(m3v.var())
        a3, a5 = a.iloc[-3 * td:], a.iloc[-5 * td:]
        monthly = a5.groupby(a5.index.to_period("M")).last().pct_change().dropna()
        price = float(close[sym].dropna().iloc[-1])
        rows[sym] = {
            "price": price,
            "vol": float(r3.std() * math.sqrt(td)),
            "downside_dev": float(math.sqrt((np.minimum(r3, 0) ** 2).mean()) * math.sqrt(td)),
            "beta": float(r3v.cov(m3v) / var) if var > 0 else np.nan,
            "down_capture": float(r3v[down].mean() / m3v[down].mean()) if down.any() else np.nan,
            "worst_drop": _max_drawdown(a5),
            "worst_month": float(monthly.min()) if len(monthly) else np.nan,
            "cagr3": float((a3.iloc[-1] / a3.iloc[0]) ** (td / len(a3)) - 1),
            "cagr5": float((a5.iloc[-1] / a5.iloc[0]) ** (td / len(a5)) - 1),
            "ret1y": float(a.iloc[-1] / a.iloc[-td] - 1),
            "vs_ma200": float(a.iloc[-1] / a.iloc[-200:].mean() - 1),
            "div_yield": float(div_12m.get(sym, 0.0) / price) if price > 0 else 0.0,
        }
    m = pd.DataFrame.from_dict(rows, orient="index")
    if benchmark not in m.index:
        raise RuntimeError(f"Benchmark {benchmark} has too little history to rank against.")

    # Sell-off behaviour
    if selloffs:
        ep = episode_ret.reindex(m.index)
        bench_ep = ep.loc[benchmark]
        seen = ep.notna().sum(axis=1)
        m["avg_selloff"] = ep.mean(axis=1)
        m["selloffs_seen"] = seen.astype(int)
        m["selloffs_beaten"] = ep.gt(bench_ep, axis=1).sum(axis=1).astype(int)
    else:
        m["avg_selloff"], m["selloffs_seen"], m["selloffs_beaten"] = np.nan, 0, 0

    # Composite risk score, ranked among the stocks only
    stocks = m.drop(index=benchmark)
    parts = pd.DataFrame({
        "vol": stocks["vol"].rank(pct=True),
        "downside_dev": stocks["downside_dev"].rank(pct=True),
        "beta": stocks["beta"].rank(pct=True),
        "down_capture": stocks["down_capture"].rank(pct=True),
        "worst_drop": (-stocks["worst_drop"]).rank(pct=True),
        "worst_month": (-stocks["worst_month"]).rank(pct=True),
    })
    m["risk_score"] = parts.mean(axis=1)
    m["risk_rank"] = m["risk_score"].rank(method="first")
    return m, selloffs


def apply_gate(stocks: pd.DataFrame, n_selloffs: int) -> pd.DataFrame:
    """Add `passes` and a plain-English `gate_note` (why a stock was left out)."""
    s = stocks.copy()
    n = len(s)
    need_seen = math.ceil(n_selloffs / 2)
    wins = s["selloffs_beaten"] / s["selloffs_seen"].where(s["selloffs_seen"] > 0)
    checks = {
        "risk": s["risk_rank"] <= max(1, math.floor(n * GATE_SAFEST_FRACTION)),
        "return": (s["cagr3"] >= GATE_MIN_CAGR) & (s["cagr5"] >= GATE_MIN_CAGR),
        "trend": s["vs_ma200"] >= GATE_MIN_VS_MA200,
        "selloffs": (wins >= GATE_MIN_SELLOFF_WINS) & (s["selloffs_seen"] >= need_seen)
        if n_selloffs else pd.Series(True, index=s.index),
    }
    s["passes"] = pd.concat(checks, axis=1).all(axis=1)
    s["gate_note"] = ""
    for key in ("selloffs", "trend", "return", "risk"):  # later keys win: show the most basic failure
        s.loc[~checks[key], "gate_note"] = GATE_NOTES[key]
    return s


# ─── Valuation ──────────────────────────────────────────────────────────
def _clean_pe(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if 0 < v < 1000 and math.isfinite(v) else np.nan


def _fetch_pe(symbol: str) -> dict | None:
    """One lookup. None = the request itself failed (worth retrying); a dict with
    NaNs = Yahoo answered but has no P/E for this symbol (not worth retrying)."""
    import yfinance as yf

    try:
        info = yf.Ticker(symbol).info or {}
    except Exception as e:
        logger.info("fundamentals %s: %s", symbol, e)
        return None
    if not (info.get("marketCap") or info.get("trailingPE") or info.get("forwardPE")):
        return None
    return {"trailing_pe": _clean_pe(info.get("trailingPE")),
            "forward_pe": _clean_pe(info.get("forwardPE"))}


def fetch_fundamentals(
    symbols: list[str], workers: int = 4, retry_waits: tuple[float, ...] = (5.0, 15.0),
) -> pd.DataFrame:
    """Trailing and forward P/E, one row per symbol whose lookup succeeded.

    Yahoo rate-limits its auth token right after a large price download, and
    lookups made in that window come back "401 Unauthorized". Those are retried
    one at a time after a pause; a symbol still failing is simply absent from
    the result, which is different from a row of NaNs (Yahoo has no P/E).
    """
    got: dict[str, dict] = {}
    todo = list(symbols)
    for attempt, wait in enumerate((0.0, *retry_waits)):
        if not todo:
            break
        if wait:
            time.sleep(wait)
        with ThreadPoolExecutor(max_workers=workers if attempt == 0 else 1) as pool:
            for sym, res in zip(todo, pool.map(_fetch_pe, todo)):
                if res is not None:
                    got[sym] = res
        todo = [s for s in todo if s not in got]
    if todo:
        logger.warning("no fundamentals for %d symbols: %s", len(todo), ", ".join(todo))
    ordered = {s: got[s] for s in symbols if s in got}  # input order, whichever pass succeeded
    return pd.DataFrame.from_dict(ordered, orient="index", columns=["trailing_pe", "forward_pe"], dtype=float)


def valuation_pe(trailing_pe: float, forward_pe: float) -> float:
    """The P/E a stock is judged on: the lower of trailing and forward.

    One-off charges inflate the trailing figure and optimistic forecasts deflate
    the forward one, so a stock is only called pricey when both say so.
    """
    vals = [v for v in (_clean_pe(trailing_pe), _clean_pe(forward_pe)) if not math.isnan(v)]
    return min(vals) if vals else np.nan


def valuation_label(pe: float) -> str:
    if pe is None or (isinstance(pe, float) and math.isnan(pe)):
        return UNKNOWN
    return PRICEY if pe >= PRICEY_PE else FAIR


def build_shortlists(stocks: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(fair, pricey) symbol lists from gate-passers, safest first.

    The fair list holds at most MAX_PER_SECTOR names per sector. Stocks with no
    P/E are left out of both lists (screen() reports them as `unpriced`) — unless
    no P/E data came back at all, in which case the fair list falls back to the
    safest gate-passers so the screen still shows something.
    """
    passed = stocks[stocks["passes"]].sort_values("risk_rank")
    have_valuation = (passed["valuation"] != UNKNOWN).any()
    pool = passed[passed["valuation"] == FAIR] if have_valuation else passed
    fair: list[str] = []
    per_sector: dict[str, int] = {}
    for sym, row in pool.iterrows():
        sector = row.get("sector", "") or "—"
        if per_sector.get(sector, 0) >= MAX_PER_SECTOR:
            continue
        per_sector[sector] = per_sector.get(sector, 0) + 1
        fair.append(sym)
        if len(fair) >= FAIR_LIST_SIZE:
            break
    pricey = list(passed[passed["valuation"] == PRICEY].index[:PRICEY_LIST_SIZE])
    return fair, pricey


# ─── Orchestration + per-day disk cache ─────────────────────────────────
_NUMERIC_COLS = [
    "price", "vol", "downside_dev", "beta", "down_capture", "worst_drop", "worst_month",
    "cagr3", "cagr5", "ret1y", "vs_ma200", "div_yield", "avg_selloff", "risk_score",
    "trailing_pe", "forward_pe", "pe",
]


def _cache_file(market: Market, day: str) -> Path:
    return CACHE_DIR / f"lowrisk_{market.key}_{day}.json"


def _save(result: LowRiskScreen, path: Path) -> None:
    payload = {
        "market": result.market, "as_of": result.as_of,
        "benchmark": result.benchmark, "median": result.median,
        "selloffs": [asdict(e) for e in result.selloffs],
        "fair": result.fair, "pricey": result.pricey,
        "unpriced": result.unpriced, "pending": result.pending,
        "table": json.loads(result.table.reset_index(names="symbol").to_json(orient="records")),
    }
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(path)
    for old in path.parent.glob(f"lowrisk_{result.market}_*.json"):
        if old != path:
            old.unlink(missing_ok=True)


def _load(path: Path) -> LowRiskScreen:
    p = json.loads(path.read_text(encoding="utf-8"))
    table = pd.DataFrame(p["table"]).set_index("symbol")
    table[_NUMERIC_COLS] = table[_NUMERIC_COLS].apply(pd.to_numeric, errors="coerce")
    return LowRiskScreen(
        market=p["market"], as_of=p["as_of"], table=table,
        benchmark=p["benchmark"], median=p["median"],
        selloffs=[Selloff(**e) for e in p["selloffs"]],
        fair=p["fair"], pricey=p["pricey"], unpriced=p["unpriced"], pending=p["pending"],
    )


def _plain(d: pd.Series) -> dict:
    """Series -> JSON-safe dict (numpy scalars unwrapped, NaN -> None)."""
    out = {}
    for k, v in d.items():
        v = v.item() if hasattr(v, "item") else v
        out[k] = None if isinstance(v, float) and math.isnan(v) else v
    return out


def _rank_market(market: Market) -> LowRiskScreen:
    """The slow part: download the index and rank it. Valuation is left pending."""
    universe = load_universe(market)
    symbols = [s for s in universe.index if s != market.benchmark]
    adj, close, div = fetch_prices(symbols + [market.benchmark])
    metrics, selloffs = compute_metrics(adj, close, div, market.benchmark, market.selloff_threshold)

    stocks = metrics.drop(index=market.benchmark).join(universe[["name", "sector"]])
    stocks["risk_rank"] = stocks["risk_rank"].astype(int)
    stocks = apply_gate(stocks, len(selloffs)).sort_values("risk_rank")
    stocks["trailing_pe"], stocks["forward_pe"], stocks["pe"], stocks["valuation"] = np.nan, np.nan, np.nan, UNKNOWN
    return LowRiskScreen(
        market=market.key,
        as_of=adj[market.benchmark].dropna().index[-1].date().isoformat(),
        table=stocks,
        benchmark=_plain(metrics.loc[market.benchmark].drop(["risk_score", "risk_rank"])),
        median=_plain(stocks[["vol", "worst_drop", "avg_selloff", "div_yield", "cagr5"]].median()),
        selloffs=selloffs,
        pending=list(stocks[stocks["passes"]].index[:VALUATION_POOL]),
    )


def _price_pending(result: LowRiskScreen) -> None:
    """Look up P/E for the pending symbols and rebuild the short lists, in place."""
    t = result.table
    found = fetch_fundamentals(result.pending)
    for sym, row in found.iterrows():
        pe = valuation_pe(row["trailing_pe"], row["forward_pe"])
        t.loc[sym, ["trailing_pe", "forward_pe", "pe"]] = [row["trailing_pe"], row["forward_pe"], pe]
        t.loc[sym, "valuation"] = valuation_label(pe)
    result.pending = [s for s in result.pending if s not in found.index]
    result.fair, result.pricey = build_shortlists(t)
    pool = list(t[t["passes"]].index[:VALUATION_POOL])
    result.unpriced = [s for s in pool if t.at[s, "valuation"] == UNKNOWN and s not in result.pending]


def screen(market_key: str = "us", use_cache: bool = True) -> LowRiskScreen:
    """Rank a whole index by risk, gate it, and price the safest names.

    The first call of the day downloads ~5 years of prices for the whole index
    (about a minute for the S&P 500); the result is cached on disk until the UTC
    date changes. P/E lookups that Yahoo refused are kept as `pending` and tried
    again on the next call, so a bad moment does not stick for the whole day.
    """
    market = MARKETS[market_key]
    cache = _cache_file(market, datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    result = None
    if use_cache and cache.exists():
        try:
            result = _load(cache)
        except Exception as e:
            logger.warning("ignoring unreadable cache %s: %s", cache.name, e)
    fresh = result is None
    if fresh:
        result = _rank_market(market)
    if result.pending:
        still_pending = len(result.pending)
        _price_pending(result)
        fresh = fresh or len(result.pending) < still_pending
    if use_cache and fresh:
        try:
            _save(result, cache)
        except OSError as e:
            logger.warning("could not write cache %s: %s", cache.name, e)
    return result


# ─── CLI ────────────────────────────────────────────────────────────────
def _print_table(t: pd.DataFrame, cur: str) -> None:
    print(f"  {'#':>4} {'ticker':<9} {'name':<30} {'sector':<24} {'price':>10} {'worst':>7} {'sell-offs':>10} {'P/E':>6} {'yield':>6}")
    for sym, r in t.iterrows():
        pe = f"{r['pe']:.0f}" if pd.notna(r["pe"]) else "—"
        print(f"  {int(r['risk_rank']):>4} {sym:<9} {str(r['name'])[:30]:<30} {str(r['sector'])[:24]:<24} "
              f"{cur}{r['price']:>9,.2f} {r['worst_drop']*100:>6.0f}% {r['avg_selloff']*100:>+9.1f}% {pe:>6} {r['div_yield']*100:>5.1f}%")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rank an index by risk and list the safest fairly-priced stocks.")
    parser.add_argument("--market", choices=list(MARKETS), default="us")
    parser.add_argument("--no-cache", action="store_true", help="ignore today's cached result")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    mk = MARKETS[args.market]
    print(f"\nScreening {mk.label} for low-risk stocks...\n")
    res = screen(args.market, use_cache=not args.no_cache)
    b = res.benchmark
    print(f"As of {res.as_of}: {len(res.table)} stocks ranked, {int(res.table['passes'].sum())} pass the quality gate.")
    print(f"{mk.benchmark_name}: worst drop {b['worst_drop']*100:.1f}%, "
          f"average sell-off {(b['avg_selloff'] or 0)*100:.1f}% over {len(res.selloffs)} sell-offs:")
    for e in res.selloffs:
        print(f"    {e.peak} -> {e.trough}  {e.depth*100:6.1f}%   {'recovered ' + e.recovered if e.recovered else 'not yet recovered'}")
    print(f"\nLow risk at a fair price (max {MAX_PER_SECTOR} per sector):")
    _print_table(res.table.loc[res.fair], mk.currency)
    print(f"\nLow risk but pricey (P/E {PRICEY_PE:.0f}+):")
    _print_table(res.table.loc[res.pricey], mk.currency)
    if res.unpriced or res.pending:
        print(f"\nNo P/E available (not listed above): {', '.join(res.unpriced + res.pending)}")
