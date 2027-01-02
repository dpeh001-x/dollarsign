"""Log probability estimates for prediction markets and score them once the markets settle.

    python forecasts.py show kalshi TICKER              rules and sources; the price stays hidden
    python forecasts.py log kalshi TICKER 0.35 --by me  save an estimate, then show the price
    python forecasts.py resolve                         look up which markets have settled
    python forecasts.py score                           Brier score, skill and calibration

Nothing here places an order or needs an account.

The scores follow Prophet Arena (prophetarena.co/docs/evaluation):
    Brier   (estimate - outcome)^2. Lower is better; always saying 50% gives 0.25.
    skill   the market's Brier minus yours, for the price at the moment you
            logged. Positive beats the market; copying the price gives 0.
    ECE     how far estimates are from how often they came true, over ten bins.
Only the latest estimate per market counts, and each event has equal weight,
because markets of one event are decided together.
"""
from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from adapters import kalshi, polymarket

DB = Path(__file__).resolve().parent / "journal" / "forecasts.db"
SOURCES = {"kalshi": kalshi, "polymarket": polymarket}

# With a wider gap between bid and ask than this, the middle says little about
# what the market thinks, so the estimate is scored but not compared.
MAX_SPREAD = 0.10

SCHEMA = """CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY, made_at TEXT NOT NULL, forecaster TEXT NOT NULL, source TEXT NOT NULL,
    market TEXT NOT NULL, event TEXT NOT NULL, question TEXT NOT NULL, rules TEXT NOT NULL,
    probability REAL NOT NULL, bid REAL, ask REAL, crowd REAL, note TEXT, settled_value REAL)"""


def _connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    db.execute(SCHEMA)
    return db


def crowd_price(market: dict[str, Any]) -> float | None:
    bid, ask = market["bid"], market["ask"]
    if bid is None and ask is None:
        return None
    bid, ask = 0.0 if bid is None else bid, 1.0 if ask is None else ask      # near 0 or 1, one side is often empty
    if not 0 <= ask - bid <= MAX_SPREAD:
        return None
    return round((bid + ask) / 2, 4)


def log(source: str, market: dict[str, Any], probability: float, forecaster: str, note: str | None = None) -> float | None:
    """Save an estimate that the market's `outcome` happens. Returns the market's price, if it has a usable one."""
    if not 0 <= probability <= 1:
        raise ValueError("the probability must be between 0 and 1")
    if market["status"] != "open":
        raise ValueError(f"this market is {market['status']}, so an estimate would not count")
    crowd = crowd_price(market)
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO forecasts (made_at, forecaster, source, market, event, question, rules, probability, bid, ask, crowd, note) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(), forecaster, source, market["id"], market["event"], market["question"],
             market["rules"], probability, market["bid"], market["ask"], crowd, note))
    return crowd


async def resolve() -> tuple[int, list[str]]:
    """Save the outcome of every logged market that has settled. Returns how many, and the markets that failed."""
    with closing(_connect()) as db:
        waiting = db.execute("SELECT DISTINCT source, market FROM forecasts WHERE settled_value IS NULL").fetchall()
    settled, failed = 0, []
    for row in waiting:
        try:
            market = await SOURCES[row["source"]].fetch_market(row["market"])
            value = market["settledAt"] if market else None
        except Exception as e:  # noqa: BLE001 - one bad market must not stop the rest
            failed.append(f"{row['source']} {row['market']}: {type(e).__name__}")
            continue
        if value is not None:
            with closing(_connect()) as db, db:
                db.execute("UPDATE forecasts SET settled_value = ? WHERE source = ? AND market = ?",
                           (value, row["source"], row["market"]))
            settled += 1
    return settled, failed


def scores() -> dict[str, Any]:
    """Scores per forecaster. Markets that paid out in part (a tie, a refund) have no yes or no, so they are left out."""
    with closing(_connect()) as db:
        rows = db.execute("SELECT * FROM forecasts WHERE id IN "
                          "(SELECT MAX(id) FROM forecasts GROUP BY forecaster, source, market) ORDER BY id").fetchall()
    return {who: _score([r for r in rows if r["forecaster"] == who]) for who in sorted({r["forecaster"] for r in rows})}


def _score(rows: list[sqlite3.Row]) -> dict[str, Any]:
    done = [r for r in rows if r["settled_value"] in (0.0, 1.0)]
    out: dict[str, Any] = {
        "waiting": sum(r["settled_value"] is None for r in rows),
        "void": sum(r["settled_value"] is not None for r in rows) - len(done),
        "markets": len(done), "events": None, "brier": None, "vsMarket": None, "ece": None, "calibration": [],
    }
    if not done:
        return out
    mine = lambda r: (r["probability"] - r["settled_value"]) ** 2
    market = lambda r: (r["crowd"] - r["settled_value"]) ** 2
    per_event = _by_event(done, mine)
    out["events"], out["brier"] = len(per_event), round(mean(per_event), 4)

    priced = [r for r in done if r["crowd"] is not None]
    if priced:
        skill = _by_event(priced, lambda r: market(r) - mine(r))
        error = stdev(skill) / len(skill) ** 0.5 if len(skill) > 1 else None
        out["vsMarket"] = {
            "events": len(skill), "brier": round(mean(_by_event(priced, mine)), 4),
            "marketBrier": round(mean(_by_event(priced, market)), 4), "skill": round(mean(skill), 4),
            "standardError": None if error is None else round(error, 4),
        }

    bins: dict[int, list[sqlite3.Row]] = {}
    for r in done:
        bins.setdefault(min(int(r["probability"] * 10), 9), []).append(r)
    out["calibration"] = [
        {"from": b / 10, "to": (b + 1) / 10, "n": len(rs), "estimated": round(mean(r["probability"] for r in rs), 4),
         "happened": round(mean(r["settled_value"] for r in rs), 4)} for b, rs in sorted(bins.items())]
    out["ece"] = round(sum(c["n"] * abs(c["estimated"] - c["happened"]) for c in out["calibration"]) / len(done), 4)
    return out


def _by_event(rows: list[sqlite3.Row], value: Any) -> list[float]:
    events: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        events.setdefault((r["source"], r["event"]), []).append(value(r))
    return [mean(v) for v in events.values()]


# Fewer events than this, and luck decides most of the score.
ENOUGH_EVENTS = 100


def _print_scores() -> None:
    table = scores()
    if not table:
        print("No estimates logged yet.")
    for who, s in table.items():
        print(f"\n{who}: {s['markets']} markets settled, {s['waiting']} waiting, {s['void']} void")
        if not s["markets"]:
            continue
        print(f"  Brier {s['brier']:.3f} over {s['events']} events (0 is perfect, always 50% gives 0.250)")
        if v := s["vsMarket"]:
            error = "" if v["standardError"] is None else f" ± {2 * v['standardError']:.3f}"
            print(f"  Against the market, {v['events']} events: you {v['brier']:.3f}, market {v['marketBrier']:.3f}, "
                  f"skill {v['skill']:+.3f}{error}")
            if v["events"] < ENOUGH_EVENTS:
                print(f"  Too few events to tell skill from luck; wait for at least {ENOUGH_EVENTS}.")
        print(f"  Calibration error {s['ece']:.3f}")
        for c in s["calibration"]:
            print(f"    said {c['from']:.0%}-{c['to']:.0%}: {c['n']:4d} markets, {c['estimated']:.0%} on average, happened {c['happened']:.0%}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("show", "log"):
        p = sub.add_parser(name)
        p.add_argument("source", choices=SOURCES)
        p.add_argument("market", help="Kalshi ticker or Polymarket id")
        if name == "log":
            p.add_argument("probability", type=float, help="0 to 1")
            p.add_argument("--by", default="me", help="who or what made the estimate")
            p.add_argument("--note")
        else:
            p.add_argument("--price", action="store_true", help="show the price too; make your estimate first")
    sub.add_parser("resolve")
    sub.add_parser("score")
    args = parser.parse_args(argv)

    if args.command == "score":
        _print_scores()
        return 0
    if args.command == "resolve":
        settled, failed = asyncio.run(resolve())
        print(f"{settled} markets settled since the last check.", *(f"\n  could not check {f}" for f in failed))
        return 1 if failed else 0

    market = asyncio.run(SOURCES[args.source].fetch_market(args.market))
    if market is None:
        print(f"No such market on {args.source}: {args.market}", file=sys.stderr)
        return 1
    if args.command == "show":
        print(f"{market['question']}\nEstimate the chance of: {market['outcome']}\n"
              f"Status: {market['status']}, closes {market['closesAt']}\n\n{market['rules']}\n")
        for s in market["resolutionSources"]:
            print(f"Decided by: {s['name']} {s['url'] if s['url'] != s['name'] else ''}")
        if args.price:
            print(f"Bid {market['bid']}, ask {market['ask']}")
        return 0
    try:
        crowd = log(args.source, market, args.probability, args.by, args.note)
    except ValueError as e:
        print(f"Not saved: {e}.", file=sys.stderr)
        return 1
    print(f"Saved {args.probability:.0%} for \"{market['outcome']}\": {market['question']}")
    print("The market has no usable price, so this one is scored but not compared." if crowd is None else f"The market says {crowd:.1%}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
