"""Signal journal + live calibration — the self-improvement loop.

Every screen run appends its signals here. Once a signal's horizon has
fully elapsed, `score_matured()` fetches what actually happened and marks
it hit/miss. `win_rates()` then blends the LIVE track record with the
back-tested rates into one win rate for up calls and one for down calls,
which the app and the forecast engine use.

This is the honest version of "an algorithm that improves": the system's
probability estimates converge toward its measured real-world accuracy
instead of staying frozen at backtest values.

Files (in quant/journal/):
    signals.csv        one row per (run_date, ticker) signal
    calibration.json   win rates as of the last daily run (a record; nothing reads it)
"""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

JOURNAL_DIR = Path(__file__).resolve().parent / "journal"
JOURNAL_DIR.mkdir(exist_ok=True)
SIGNALS_CSV = JOURNAL_DIR / "signals.csv"
CALIBRATION_JSON = JOURNAL_DIR / "calibration.json"

HORIZON_TRADING_DAYS = 10
MATURITY_CALENDAR_DAYS = 16  # ~10 trading days + weekend buffer

# How often a call was right, i.e. the price had moved its way 10 sessions later.
# Measured by replaying the app's models over 23 US and Hong Kong stocks,
# 2019-2026, on days they had not seen: 23,620 up calls were right 55.8% of the
# time, 10,758 down calls 48.6%. On any day the same stocks were up 54.0% of
# the time and down 45.5%, so most of this is the market, not the model.
#
# One rate per direction, whatever the confidence: calls made with more of it
# were not right more often (10 points more: -0.4 points, 95% range -1.4 to
# +0.6, next to how often the stock rises anyway).
BACKTEST_WIN = {"long": 0.56, "short": 0.49}

# The back-tested rate counts as this many live results. Calls made in the same
# weeks win or lose together, so a few hundred of them say little: with a weight
# of 40, a single month of the replay would have moved the up-call rate to
# anything from 22% to 86%. With 2,000 it stays within 51-61%, and is closer to
# what the next three months brought.
PRIOR_WEIGHT = 2000


def _load() -> pd.DataFrame:
    if SIGNALS_CSV.exists():
        # round_trip: keep floats byte-stable across load/save cycles
        df = pd.read_csv(SIGNALS_CSV, parse_dates=["run_date", "scored_date"],
                         float_precision="round_trip")
        # pandas 3 forbids assigning bool into a float64 (all-NaN) column —
        # store hit as float 1.0/0.0 and force the dtype up front.
        if "hit" in df.columns:
            df["hit"] = df["hit"].astype("float64")
        return df
    return pd.DataFrame(columns=[
        "run_date", "ticker", "direction", "proba", "conf", "spot",
        "horizon_days", "status", "outcome_return", "hit", "scored_date",
    ])


def _save(df: pd.DataFrame) -> None:
    df.to_csv(SIGNALS_CSV, index=False)


def log_signals(results: list) -> int:
    """Append today's screen results (list of objects with .ticker/.signal/
    .proba/.confidence/.last_close, or equivalent dicts). Skips flats and
    duplicates for the same (run_date, ticker). Returns rows added."""
    df = _load()
    today = pd.Timestamp(date.today())
    added = 0
    for r in results:
        # Per-row isolation: one malformed result must not lose the batch.
        try:
            get = (lambda k, rr=r: getattr(rr, k, None) if not isinstance(rr, dict) else rr.get(k))
            signal = get("signal")
            if signal not in ("long", "short"):
                continue
            ticker = get("ticker")
            dup = df[(df["ticker"] == ticker) & (df["run_date"] == today)]
            if len(dup) > 0:
                continue
            conf = get("confidence") if get("confidence") is not None else get("conf")
            spot = get("last_close") if get("last_close") is not None else get("spot")
            df.loc[len(df)] = {
                "run_date": today, "ticker": ticker, "direction": signal,
                "proba": float(get("proba")), "conf": float(conf),
                "spot": float(spot) if spot else np.nan,
                "horizon_days": HORIZON_TRADING_DAYS, "status": "open",
                "outcome_return": np.nan, "hit": np.nan, "scored_date": pd.NaT,
            }
            added += 1
        except (TypeError, ValueError) as e:
            logger.error("log_signals: skipping malformed result %r: %s", r, e)
    if added:
        _save(df)
    return added


def score_matured() -> int:
    """Score open signals whose maturity window has passed. Uses the close
    of the first bar ON/AFTER run_date as entry and the close HORIZON
    trading bars later as exit. No look-ahead: only fully-elapsed signals
    are scored. Returns number scored."""
    from data import sources  # local import to avoid cycles

    df = _load()
    if df.empty:
        return 0
    now = pd.Timestamp(date.today())
    open_mask = (df["status"] == "open") & (df["run_date"] <= now - pd.Timedelta(days=MATURITY_CALENDAR_DAYS))
    scored = 0
    failures = 0
    for idx in df[open_mask].index:
        row = df.loc[idx]
        try:
            start = (row["run_date"] - pd.Timedelta(days=10)).date().isoformat()
            bars = sources.get_bars(row["ticker"], start, use_cache=True)
            bars = bars[~bars.index.duplicated(keep="first")]
            # tz guard: normalize both sides to UTC regardless of source
            if bars.index.tz is None:
                bars.index = bars.index.tz_localize("UTC")
            run_ts = row["run_date"]
            run_ts = run_ts.tz_localize("UTC") if run_ts.tzinfo is None else run_ts.tz_convert("UTC")
            entry_pos_candidates = bars.index[bars.index >= run_ts]
            if len(entry_pos_candidates) == 0:
                continue
            entry_i = bars.index.get_loc(entry_pos_candidates[0])
            exit_i = entry_i + int(row["horizon_days"])
            if exit_i >= len(bars):
                continue  # horizon not fully elapsed in trading days yet
            entry_px = float(bars["close"].iloc[entry_i])
            exit_px = float(bars["close"].iloc[exit_i])
            ret = exit_px / entry_px - 1.0
            directional = ret if row["direction"] == "long" else -ret
            df.loc[idx, "outcome_return"] = round(directional, 5)
            df.loc[idx, "hit"] = 1.0 if directional > 0 else 0.0  # float, pandas-3 safe
            df.loc[idx, "status"] = "scored"
            df.loc[idx, "scored_date"] = now
            scored += 1
        except Exception as e:
            failures += 1
            logger.error("scoring %s/%s FAILED: %s: %s",
                         row["ticker"], row["run_date"], type(e).__name__, e)
    if failures:
        logger.error("score_matured: %d signal(s) failed to score — investigate, "
                     "they will be retried next run", failures)
    if scored:
        _save(df)
    return scored


def win_rates() -> dict[str, dict]:
    """For "long" and "short" calls: how often they were right in back-tests,
    how often live, and the two blended into `win`, the best current estimate.
    win = (backtest_win*PRIOR_WEIGHT + live_wins) / (PRIOR_WEIGHT + live_n)"""
    df = _load()
    scored = df[df["status"] == "scored"]
    out = {}
    for direction, backtest_win in BACKTEST_WIN.items():
        live = scored[scored["direction"] == direction]
        live_n = int(len(live))
        live_wins = int(live["hit"].sum()) if live_n else 0
        out[direction] = {
            "backtest_win": backtest_win,
            "live_n": live_n,
            "live_win": round(live_wins / live_n, 4) if live_n else None,
            "win": round((backtest_win * PRIOR_WEIGHT + live_wins) / (PRIOR_WEIGHT + live_n), 4),
            "avg_move": round(float(live["outcome_return"].abs().mean()), 5) if live_n else None,
        }
    return out


def calibrate() -> dict:
    """Write the current win rates to calibration.json, for the record, and return them."""
    out = {"updated": datetime.now(timezone.utc).isoformat(), "calls": win_rates()}
    CALIBRATION_JSON.write_text(json.dumps(out, indent=2))
    return out


def get_calibrated_win(direction: str) -> float:
    """Current best estimate of how often a "long" or "short" call is right."""
    return win_rates()[direction]["win"]


def journal_stats() -> dict:
    df = _load()
    scored = df[df["status"] == "scored"]
    return {
        "total_signals": int(len(df)),
        "open": int((df["status"] == "open").sum()),
        "scored": int(len(scored)),
        "live_win_rate": round(float(scored["hit"].mean()), 4) if len(scored) else None,
        "avg_outcome": round(float(scored["outcome_return"].mean()), 5) if len(scored) else None,
    }


if __name__ == "__main__":
    print("Journal:", journal_stats())
    n = score_matured()
    print(f"Scored {n} matured signals")
    cal = calibrate()
    for name, b in cal["calls"].items():
        live = f"{b['live_win']:.0%} on {b['live_n']}" if b["live_n"] else "no live data"
        print(f"  {name:>5s}: win {b['win']:.1%}  (back-tests {b['backtest_win']:.0%}, live: {live})")
