"""Log probability estimates for prediction markets and score them once the markets settle.

    python forecasts.py show kalshi TICKER              rules and sources; the price stays hidden
    python forecasts.py log kalshi TICKER 0.35 --by me  save an estimate, then show the price
    python forecasts.py cost kalshi TICKER yes 100      what buying $100 would cost now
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

Each estimate also gets a paper trade: $100 on the side it favours, bought from
the order book of that moment with slippage and fees, and held to the end. No
trade if costs eat the whole advantage. It shows whether being right would have
paid, which a good Brier score alone does not.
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

import httpx

import costs
from adapters import kalshi, polymarket

DB = Path(__file__).resolve().parent / "journal" / "forecasts.db"
SOURCES = {"kalshi": kalshi, "polymarket": polymarket}

# With a wider gap between bid and ask than this, the middle says little about
# what the market thinks, so the estimate is scored but not compared.
MAX_SPREAD = 0.10

PAPER_STAKE = 100.0

SCHEMA = """CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY, made_at TEXT NOT NULL, forecaster TEXT NOT NULL, source TEXT NOT NULL,
    market TEXT NOT NULL, event TEXT NOT NULL, question TEXT NOT NULL, rules TEXT NOT NULL,
    probability REAL NOT NULL, bid REAL, ask REAL, crowd REAL, note TEXT, settled_value REAL)"""
# Added later, so a journal from before gets them on opening. Empty: no paper trade.
PAPER_COLUMNS = {"side": "TEXT", "contracts": "REAL", "cost": "REAL", "fee": "REAL", "slippage": "REAL", "middle": "REAL"}


def _connect() -> sqlite3.Connection:
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB)
    db.row_factory = sqlite3.Row
    wanted = {**PAPER_COLUMNS, "settled_at": "TEXT"}
    have = lambda: {row["name"] for row in db.execute("PRAGMA table_info(forecasts)")}
    if not wanted.keys() <= have():
        with db:
            db.execute("BEGIN IMMEDIATE")                   # the page asks for several things at once: one sets up, the rest wait
            db.execute(SCHEMA)
            for name in wanted.keys() - have():
                db.execute(f"ALTER TABLE forecasts ADD COLUMN {name} {wanted[name]}")
    return db


def crowd_price(market: dict[str, Any]) -> float | None:
    bid, ask = market["bid"], market["ask"]
    if bid is None and ask is None:
        return None
    bid, ask = 0.0 if bid is None else bid, 1.0 if ask is None else ask      # near 0 or 1, one side is often empty
    if not 0 <= ask - bid <= MAX_SPREAD:
        return None
    return round((bid + ask) / 2, 4)


def paper_trade(source: str, market: dict[str, Any], book: costs.Book, probability: float) -> dict[str, Any] | None:
    """$100 on the side that looks cheap at `probability`, or None if neither does after costs."""
    for side, worth in (("yes", probability), ("no", 1 - probability)):
        if trade := costs.buy(source, market["fees"], book, side, PAPER_STAKE, worth):
            return {**trade, "middle": costs.middle(book, side)}
    return None


def log(source: str, market: dict[str, Any], probability: float, forecaster: str, note: str | None = None,
        book: costs.Book | None = None) -> dict[str, Any]:
    """Save an estimate that the market's `outcome` happens, with a paper trade if there is a book.
    Returns the market's price ("crowd", None without a usable one) and the trade (or None)."""
    if not 0 <= probability <= 1:
        raise ValueError("the probability must be between 0 and 1")
    if market["status"] != "open":
        raise ValueError(f"this market is {market['status']}, so an estimate would not count")
    crowd = crowd_price(market)
    trade = paper_trade(source, market, book, probability) if book else None
    row = {
        "made_at": datetime.now(timezone.utc).isoformat(), "forecaster": forecaster, "source": source, "market": market["id"],
        "event": market["event"], "question": market["question"], "rules": market["rules"], "probability": probability,
        "bid": market["bid"], "ask": market["ask"], "crowd": crowd, "note": note,
        **{name: trade[name] if trade else None for name in PAPER_COLUMNS},
    }
    with closing(_connect()) as db, db:
        db.execute(f"INSERT INTO forecasts ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
    return {"crowd": crowd, "trade": trade}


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
                db.execute("UPDATE forecasts SET settled_value = ?, settled_at = ? WHERE source = ? AND market = ? AND settled_value IS NULL",
                           (value, datetime.now(timezone.utc).isoformat(), row["source"], row["market"]))
            settled += 1
    return settled, failed


def latest() -> list[dict[str, Any]]:
    """Each forecaster's latest estimate per market, newest first."""
    columns = "made_at, forecaster, source, market, question, probability, crowd, settled_value"
    with closing(_connect()) as db:
        rows = db.execute(f"SELECT {columns} FROM forecasts WHERE id IN "
                          "(SELECT MAX(id) FROM forecasts GROUP BY forecaster, source, market) ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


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
        "paper": _paper(rows),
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


def _paper(rows: list[sqlite3.Row]) -> dict[str, Any] | None:
    """Result of the settled paper trades. Partial payouts count here: the money is real either way."""
    done = [r for r in rows if r["settled_value"] is not None and r["side"]]
    if not done:
        return None
    payout = lambda r: r["contracts"] * (r["settled_value"] if r["side"] == "yes" else 1 - r["settled_value"])
    staked, profit = sum(r["cost"] for r in done), sum(payout(r) - r["cost"] for r in done)
    spread = sum(r["cost"] - r["fee"] - r["slippage"] - r["contracts"] * r["middle"] for r in done if r["middle"] is not None)
    return {
        "trades": len(done), "events": len({(r["source"], r["event"]) for r in done}), "staked": round(staked, 2),
        "profit": round(profit, 2), "return": round(profit / staked, 4), "fees": round(sum(r["fee"] for r in done), 2),
        "slippage": round(sum(r["slippage"] for r in done), 2), "spread": round(spread, 2),
    }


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
        if p := s["paper"]:
            print(f"  Paper trades: {p['trades']} in {p['events']} events, ${p['staked']:,.0f} spent, result ${p['profit']:+,.2f} "
                  f"({p['return']:+.1%}) after ${p['fees']:,.2f} fees, ${p['spread']:,.2f} spread, ${p['slippage']:,.2f} slippage")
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


def _print_cost(args: argparse.Namespace, market: dict[str, Any]) -> int:
    if market["status"] != "open":
        print(f"This market is {market['status']}.", file=sys.stderr)
        return 1
    book = asyncio.run(SOURCES[args.source].fetch_book(args.market))
    try:
        t = costs.buy(args.source, market["fees"], book, args.side, args.stake) if book else None
    except ValueError as e:
        print(f"Cannot work out the cost: {e}.", file=sys.stderr)
        return 1
    if t is None:
        print(f"Nobody is selling {args.side} right now.")
        return 1
    print(f"{market['question']} ({args.side})\n"
          f"  {t['contracts']:g} contracts for ${t['cost']:.2f}, paying ${t['contracts']:g} if right"
          + ("" if t["filled"] else "; that is all the book has"))
    print(f"  best price {t['bestPrice']:.3f}, average {t['averagePrice']:.3f}, slippage ${t['slippage']:.2f}, fee ${t['fee']:.2f}")
    middle = costs.middle(book, args.side)
    print(f"  pays off only if the chance is above {t['breakEven']:.1%}" + (f"; the market says {middle:.1%}" if middle else ""))
    return 0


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
    p = sub.add_parser("cost")
    p.add_argument("source", choices=SOURCES)
    p.add_argument("market", help="Kalshi ticker or Polymarket id")
    p.add_argument("side", choices=("yes", "no"))
    p.add_argument("stake", type=float, help="dollars, fees included")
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
    if args.command == "cost":
        return _print_cost(args, market)

    try:
        book = asyncio.run(SOURCES[args.source].fetch_book(args.market))
    except httpx.HTTPError:
        book = None
    try:
        saved = log(args.source, market, args.probability, args.by, args.note, book)
    except costs.UnknownFees as e:
        print(f"No paper trade: {e}.")
        saved = log(args.source, market, args.probability, args.by, args.note)
    except ValueError as e:
        print(f"Not saved: {e}.", file=sys.stderr)
        return 1
    print(f"Saved {args.probability:.0%} for \"{market['outcome']}\": {market['question']}")
    print("The market has no usable price, so this one is scored but not compared." if saved["crowd"] is None
          else f"The market says {saved['crowd']:.1%}.")
    if t := saved["trade"]:
        print(f"Paper trade: {t['contracts']:g} {t['side']} for ${t['cost']:.2f}, of which ${t['fee']:.2f} is fees.")
    elif book:
        print("No paper trade: after costs, neither side is cheap enough at your estimate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
