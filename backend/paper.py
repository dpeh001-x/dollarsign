"""A paper account for prediction markets, with the guardrails a real one would need.

    python paper.py propose kalshi TICKER --by me --stake 50   suggest a trade from a logged estimate
    python paper.py approve 3                                  look at it, type "yes", and it is filled on paper
    python paper.py reject 3
    python paper.py stop "why" / python paper.py resume        halt and restart all trading
    python paper.py status

Simulation only: there is no wallet, no key and no code that sends an order.

Four guardrails, checked when a trade is proposed and again when it is filled:
    caps        on each trade, market, event and the whole account (LIMITS)
    fresh data  prices older than a few seconds, or that contradict each other, are refused;
                three bad readings in a row stop all trading
    loss stop   losing too much within a day stops all trading
    approval    nothing is filled until a person types "yes" at a terminal

A stop stays until someone runs `resume`.
"""
from __future__ import annotations

import argparse
import asyncio
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

import costs
import forecasts

# Dollars, fees included. Open trades count at what they cost, the most they can lose.
LIMITS = {"trade": 100.0, "market": 100.0, "event": 200.0, "account": 1000.0, "dailyLoss": 200.0}

MAX_AGE = 15.0                       # seconds between asking for prices and using them
MAX_DISAGREEMENT = 0.02              # between the quoted price and the best offer in the book
BAD_READINGS = 3                     # in a row, before all trading stops
PROPOSAL_LIFE = timedelta(minutes=30)
PRICE_TOLERANCE = 0.01               # how much dearer a trade may get between showing it and filling it

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY, forecast INTEGER NOT NULL, status TEXT NOT NULL, proposed_at TEXT NOT NULL, decided_at TEXT,
    stake REAL NOT NULL, side TEXT NOT NULL, contracts REAL NOT NULL, cost REAL NOT NULL, fee REAL NOT NULL, slippage REAL NOT NULL);
CREATE TABLE IF NOT EXISTS guard (id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, reason TEXT);"""

ORDERS = ("SELECT o.*, f.source, f.market, f.event, f.question, f.probability, f.forecaster, f.settled_value, f.settled_at "
          "FROM orders o JOIN forecasts f ON f.id = o.forecast ")


class Refused(Exception):
    """A guardrail said no."""


class BadData(Refused):
    """The prices cannot be trusted."""


def _connect() -> sqlite3.Connection:
    db = forecasts._connect()
    db.executescript(SCHEMA)
    db.isolation_level = None        # transactions are opened by hand, so a check and the fill after it cannot be split
    return db


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ─── Stop switch ───

def _note(db: sqlite3.Connection, kind: str, reason: str | None = None) -> None:
    db.execute("INSERT INTO guard (at, kind, reason) VALUES (?,?,?)", (_now().isoformat(), kind, reason))


def stopped(db: sqlite3.Connection) -> str | None:
    """Why trading is stopped, or None if it is not."""
    row = db.execute("SELECT kind, reason FROM guard WHERE kind IN ('stop', 'resume') ORDER BY id DESC LIMIT 1").fetchone()
    return (row["reason"] or "no reason given") if row and row["kind"] == "stop" else None


def stop(reason: str) -> None:
    with closing(_connect()) as db:
        _note(db, "stop", reason)


def resume() -> None:
    with closing(_connect()) as db:
        _note(db, "resume")


def _bad_reading(reason: str) -> None:
    with closing(_connect()) as db:
        _note(db, "bad", reason)
        last = db.execute("SELECT kind FROM guard WHERE kind != 'stop' ORDER BY id DESC LIMIT ?", (BAD_READINGS,)).fetchall()
        if len(last) == BAD_READINGS and all(r["kind"] == "bad" for r in last) and not stopped(db):
            _note(db, "stop", f"{BAD_READINGS} bad price readings in a row, the last one: {reason}")


def _check_losses(db: sqlite3.Connection) -> None:
    """Stop if trades that settled in the past day, and since the last `resume`, lost too much."""
    since = (_now() - timedelta(days=1)).isoformat()
    row = db.execute("SELECT MAX(at) AS at FROM guard WHERE kind = 'resume'").fetchone()
    since = max(since, row["at"] or since)
    rows = db.execute(ORDERS + "WHERE o.status = 'filled' AND f.settled_value IS NOT NULL AND f.settled_at > ?", (since,)).fetchall()
    result = sum(map(profit, rows))
    if result <= -LIMITS["dailyLoss"] and not stopped(db):
        _note(db, "stop", f"lost ${-result:,.2f} within a day")


def profit(order: sqlite3.Row) -> float:
    value = order["settled_value"] if order["side"] == "yes" else 1 - order["settled_value"]
    return order["contracts"] * value - order["cost"]


# ─── Prices ───

async def read_prices(source: str, market_id: str) -> tuple[dict[str, Any], costs.Book]:
    """The market and its book, or BadData when they are missing, old or contradict each other."""
    site, started = forecasts.SOURCES[source], time.monotonic()
    try:
        market, book = await asyncio.gather(site.fetch_market(market_id), site.fetch_book(market_id))
        if market is None or book is None:
            raise Refused(f"no such market on {source}")
        if market["status"] != "open":
            raise Refused(f"this market is {market['status']}")
        check_prices(market, book, time.monotonic() - started)
    except BadData as e:
        _bad_reading(str(e))
        raise
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
        reason = f"{source} did not answer as expected ({type(e).__name__})"
        _bad_reading(reason)
        raise BadData(reason) from e
    with closing(_connect()) as db:
        _note(db, "ok")
    return market, book


def check_prices(market: dict[str, Any], book: costs.Book, age: float) -> None:
    if age > MAX_AGE:
        raise BadData(f"the prices took {age:.0f} seconds to arrive, so they may be out of date")
    if any(not 0 < price < 1 or size < 0 for side in book.values() for price, size in side):
        raise BadData("the book has prices outside $0 to $1")
    if book["yes"] and book["no"] and book["yes"][0][0] + book["no"][0][0] < 1 - 1e-9:
        raise BadData("the book offers both sides for less than $1 together, which cannot last")
    quotes = {"yes": market["ask"], "no": None if market["bid"] is None else 1 - market["bid"]}
    for side, quote in quotes.items():
        if quote is not None and book[side] and abs(book[side][0][0] - quote) > MAX_DISAGREEMENT + 1e-9:
            raise BadData(f"the quoted price ({quote:.3f}) and the book ({book[side][0][0]:.3f}) disagree")


# ─── Trades ───

def _room(db: sqlite3.Connection, source: str, market: str, event: str) -> tuple[float, str]:
    """How much more may be spent here, and which cap sets it."""
    rows = db.execute(ORDERS + "WHERE o.status = 'filled' AND f.settled_value IS NULL").fetchall()
    used = {
        "trade": 0.0,
        "market": sum(r["cost"] for r in rows if (r["source"], r["market"]) == (source, market)),
        "event": sum(r["cost"] for r in rows if (r["source"], r["event"]) == (source, event)),
        "account": sum(r["cost"] for r in rows),
    }
    return min(((LIMITS[name] - spent, name) for name, spent in used.items()), key=lambda cap: cap[0])


def _check(db: sqlite3.Connection, source: str, market: str, event: str, amount: float) -> None:
    _check_losses(db)
    if reason := stopped(db):
        raise Refused(f"all trading is stopped: {reason}")
    room, cap = _room(db, source, market, event)
    if amount > room + 1e-6:
        raise Refused(f"${amount:,.2f} is over the cap per {cap} (${LIMITS[cap]:,.0f}, ${max(room, 0):,.2f} left)")


async def propose(source: str, market_id: str, forecaster: str, stake: float) -> dict[str, Any]:
    """Save a trade on the side the forecaster's latest estimate favours, for a person to approve."""
    if not stake > 0:
        raise Refused("the stake must be above 0")
    with closing(_connect()) as db:
        estimate = db.execute("SELECT * FROM forecasts WHERE source = ? AND market = ? AND forecaster = ? ORDER BY id DESC LIMIT 1",
                              (source, market_id, forecaster)).fetchone()
        if estimate is None:
            raise Refused(f"{forecaster} has no estimate for this market; log one first with forecasts.py")
        _check(db, source, market_id, estimate["event"], stake)
    market, book = await read_prices(source, market_id)
    for side, worth in (("yes", estimate["probability"]), ("no", 1 - estimate["probability"])):
        if trade := _price(source, market, book, side, stake, worth):
            break
    else:
        raise Refused("after costs, neither side is cheap enough at this estimate")
    with closing(_connect()) as db:
        cursor = db.execute(
            "INSERT INTO orders (forecast, status, proposed_at, stake, side, contracts, cost, fee, slippage) VALUES (?,?,?,?,?,?,?,?,?)",
            (estimate["id"], "proposed", _now().isoformat(), stake, side, trade["contracts"], trade["cost"], trade["fee"], trade["slippage"]))
        return {"id": cursor.lastrowid, "question": market["question"], "outcome": market["outcome"], **trade}


def _price(source: str, market: dict[str, Any], book: costs.Book, side: str, stake: float, worth: float) -> dict[str, Any] | None:
    try:
        return costs.buy(source, market["fees"], book, side, stake, worth)
    except costs.UnknownFees as e:
        raise Refused(str(e)) from e


def _proposal(db: sqlite3.Connection, order_id: int) -> sqlite3.Row:
    order = db.execute(ORDERS + "WHERE o.id = ?", (order_id,)).fetchone()
    if order is None:
        raise Refused(f"there is no trade {order_id}")
    if order["status"] == "proposed" and _now() - datetime.fromisoformat(order["proposed_at"]) > PROPOSAL_LIFE:
        db.execute("UPDATE orders SET status = 'expired', decided_at = ? WHERE id = ? AND status = 'proposed'", (_now().isoformat(), order_id))
        raise Refused(f"trade {order_id} is more than {PROPOSAL_LIFE.seconds // 60} minutes old; propose it again")
    if order["status"] != "proposed":
        raise Refused(f"trade {order_id} is already {order['status']}")
    return order


async def preview(order_id: int) -> dict[str, Any]:
    """The proposed trade at the prices of this moment."""
    with closing(_connect()) as db:
        order = _proposal(db, order_id)
        _check(db, order["source"], order["market"], order["event"], order["stake"])
    market, book = await read_prices(order["source"], order["market"])
    trade = _price(order["source"], market, book, order["side"], order["stake"], _worth(order))
    if trade is None:
        raise Refused("the price has moved, and this trade no longer pays at the estimate")
    return {"id": order_id, "question": order["question"], "outcome": market["outcome"], "estimate": order["probability"], **trade}


def _worth(order: sqlite3.Row) -> float:
    return order["probability"] if order["side"] == "yes" else 1 - order["probability"]


async def fill(order_id: int, shown: dict[str, Any]) -> dict[str, Any]:
    """Fill on paper what a person just approved. Reads the prices and checks every guardrail again."""
    with closing(_connect()) as db:
        order = _proposal(db, order_id)
    market, book = await read_prices(order["source"], order["market"])
    trade = _price(order["source"], market, book, order["side"], order["stake"], _worth(order))
    if trade is None or trade["breakEven"] > shown["breakEven"] + PRICE_TOLERANCE:
        raise Refused("the price moved while you were deciding; look at it again")
    with closing(_connect()) as db:
        with_stop = None
        db.execute("BEGIN IMMEDIATE")
        try:
            _proposal(db, order_id)
            _check(db, order["source"], order["market"], order["event"], trade["cost"])
            db.execute("UPDATE orders SET status = 'filled', decided_at = ?, contracts = ?, cost = ?, fee = ?, slippage = ? WHERE id = ?",
                       (_now().isoformat(), trade["contracts"], trade["cost"], trade["fee"], trade["slippage"], order_id))
        except Refused as e:
            with_stop = e                                    # keep a stop or expiry that the checks just recorded
        db.execute("COMMIT")
    if with_stop:
        raise with_stop
    return trade


def reject(order_id: int) -> None:
    with closing(_connect()) as db:
        _proposal(db, order_id)
        db.execute("UPDATE orders SET status = 'rejected', decided_at = ? WHERE id = ? AND status = 'proposed'", (_now().isoformat(), order_id))


def status() -> dict[str, Any]:
    with closing(_connect()) as db:
        _check_losses(db)
        rows = db.execute(ORDERS + "ORDER BY o.id").fetchall()
        reason = stopped(db)
    filled = [r for r in rows if r["status"] == "filled"]
    still_open = [r for r in filled if r["settled_value"] is None]
    show = lambda r: {k: r[k] for k in ("id", "source", "market", "question", "side", "contracts", "cost", "forecaster")}
    return {
        "stopped": reason,
        "limits": LIMITS,
        "atRisk": round(sum(r["cost"] for r in still_open), 2),
        "settledTrades": len(filled) - len(still_open),
        "profit": round(sum(profit(r) for r in filled if r["settled_value"] is not None), 2),
        "open": [show(r) for r in still_open],
        "settled": [{**show(r), "profit": round(profit(r), 2)} for r in reversed(filled) if r["settled_value"] is not None],
        "proposed": [show(r) for r in rows if r["status"] == "proposed"
                     and _now() - datetime.fromisoformat(r["proposed_at"]) <= PROPOSAL_LIFE],
    }


# ─── Command line ───

def _describe(t: dict[str, Any]) -> str:
    return (f"{t['question']}\n  buy {t['contracts']:g} {t['side']} (\"yes\" is {t['outcome']}) for ${t['cost']:.2f}, "
            f"of which ${t['fee']:.2f} is fees\n  pays off only if the chance of {t['side']} is above {t['breakEven']:.1%}")


def _approve(order_id: int) -> None:
    if not sys.stdin.isatty():
        raise Refused("a person has to approve trades at a terminal; scripts cannot")
    shown = asyncio.run(preview(order_id))
    print(f"{_describe(shown)}\n  the estimate for \"{shown['outcome']}\" was {shown['estimate']:.0%}")
    if input('Type "yes" to fill this on paper: ').strip().lower() != "yes":
        print("Not filled. The proposal stays open until it expires.")
        return
    trade = asyncio.run(fill(order_id, shown))
    print(f"Filled on paper: {trade['contracts']:g} {trade['side']} for ${trade['cost']:.2f}.")


def _print_status() -> None:
    s = status()
    print(f"STOPPED: {s['stopped']}" if s["stopped"] else "Trading on paper is allowed.")
    print(f"At risk ${s['atRisk']:,.2f} of ${LIMITS['account']:,.0f}. Settled: {s['settledTrades']} trades, result ${s['profit']:+,.2f}.")
    for name in ("proposed", "open"):
        for t in s[name]:
            print(f"  {name} {t['id']}: {t['contracts']:g} {t['side']} for ${t['cost']:.2f}, {t['question']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("propose")
    p.add_argument("source", choices=forecasts.SOURCES)
    p.add_argument("market", help="Kalshi ticker or Polymarket id")
    p.add_argument("--by", default="me", help="whose estimate to use")
    p.add_argument("--stake", type=float, default=50, help="dollars, fees included")
    for name in ("approve", "reject"):
        sub.add_parser(name).add_argument("id", type=int)
    sub.add_parser("stop").add_argument("reason", nargs="?", default="stopped by hand")
    sub.add_parser("resume")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    try:
        if args.command == "propose":
            t = asyncio.run(propose(args.source, args.market, args.by, args.stake))
            print(f"{_describe(t)}\nProposed as trade {t['id']}. Nothing is filled until you run: python paper.py approve {t['id']}")
        elif args.command == "approve":
            _approve(args.id)
        elif args.command == "reject":
            reject(args.id)
            print("Rejected.")
        elif args.command == "stop":
            stop(args.reason)
            print("All trading is stopped until you run: python paper.py resume")
        elif args.command == "resume":
            resume()
            print("Trading on paper is allowed again.")
        else:
            _print_status()
    except Refused as e:
        print(f"Refused: {e}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
