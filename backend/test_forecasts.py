"""Offline tests: market details, price history, the forecast log and its scores.

Run:
    pytest test_forecasts.py
"""
from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import costs
import forecasts
from adapters import kalshi, polymarket, retry

KALSHI = {"ticker": "KXT-1", "event_ticker": "KXT", "title": "Will it?", "status": "active", "rules_primary": "If A.",
          "rules_secondary": "Unless B.", "yes_bid_dollars": "0.4000", "yes_ask_dollars": "0.4400",
          "last_price_dollars": "0.4100", "open_time": "2026-01-01T00:00:00Z", "close_time": "2027-06-01T00:00:00Z"}
EVENT = {"series_ticker": "KXS", "category": "Economics", "settlement_sources": [{"name": "BLS", "url": "https://bls.gov"}]}
SERIES = {"fee_type": "quadratic", "fee_multiplier": 1, "contract_terms_url": "https://x/terms.pdf"}
POLY = {"id": "7", "question": "Will it?", "description": "Resolves Yes if A.", "outcomes": '["Yes", "No"]',
        "outcomePrices": '["0.4", "0.6"]', "clobTokenIds": '["11", "12"]', "bestBid": 0.39, "bestAsk": 0.41,
        "closed": False, "acceptingOrders": True, "events": [{"id": "70"}]}


@pytest.fixture(autouse=True)
def journal(tmp_path, monkeypatch):
    monkeypatch.setattr(forecasts, "DB", tmp_path / "journal" / "forecasts.db")


def market(id="M1", event="E1", bid=0.49, ask=0.51, status="open", settled=None):
    return {"id": id, "event": event, "question": "Q", "outcome": "Yes", "rules": "R", "bid": bid, "ask": ask,
            "status": status, "settledAt": settled, "fees": {"type": "quadratic", "multiplier": 1}}


def settle(monkeypatch, **values):
    async def fetch(market_id):
        if isinstance(values.get(market_id), Exception):
            raise values[market_id]
        return market(market_id, settled=values.get(market_id))
    monkeypatch.setattr(kalshi, "fetch_market", fetch)
    return asyncio.run(forecasts.resolve())


def serve(monkeypatch, answer):
    """Answer every request the adapters make with `answer(path, params)` -> (status, json)."""
    real = httpx.AsyncClient

    def handler(request):
        status, body = answer(request.url.path, dict(request.url.params))
        return httpx.Response(status, json=body)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: real(**k, transport=httpx.MockTransport(handler)))


def test_kalshi_rules_sources_and_outcome():
    d = kalshi.normalize_detail(KALSHI, EVENT, SERIES)
    assert d["rules"] == "If A.\n\nUnless B." and d["resolutionSources"][0]["name"] == "BLS"
    assert (d["status"], d["bid"], d["ask"], d["settledAt"]) == ("open", 0.40, 0.44, None)
    special = {**EVENT, "fee_type_override": "quadratic", "fee_multiplier_override": 0.5}
    assert kalshi.normalize_detail(KALSHI, special, SERIES)["fees"] == {"type": "quadratic", "multiplier": 0.5}
    done = kalshi.normalize_detail({**KALSHI, "status": "finalized", "settlement_value_dollars": "0.0000"}, EVENT, SERIES)
    assert done["status"] == "settled" and done["settledAt"] == 0.0
    # decided but not final: the result can still be disputed
    early = kalshi.normalize_detail({**KALSHI, "status": "determined", "settlement_value_dollars": "1.0000"}, EVENT, SERIES)
    assert early["status"] == "closed" and early["settledAt"] is None


def test_kalshi_empty_side_of_the_book_is_not_a_price():
    d = kalshi.normalize_detail({**KALSHI, "yes_bid_dollars": "0.0000", "yes_ask_dollars": "1.0000"}, EVENT, SERIES)
    assert d["bid"] is None and d["ask"] is None


def test_polymarket_rules_and_outcome():
    d = polymarket.normalize_detail(POLY)
    assert (d["rules"], d["event"], d["status"], d["settledAt"]) == ("Resolves Yes if A.", "70", "open", None)
    closed = {**POLY, "closed": True}
    assert polymarket.normalize_detail(closed)["settledAt"] is None                       # closed, not decided yet
    assert polymarket.normalize_detail({**closed, "outcomePrices": '["0", "1"]'})["settledAt"] == 0.0
    half = {**closed, "outcomePrices": '["0.5", "0.5"]', "umaResolutionStatus": "resolved"}
    assert polymarket.normalize_detail(half)["settledAt"] == 0.5


def test_kalshi_history_falls_back_to_the_archive(monkeypatch):
    def answer(path, params):
        if "historical" in path:
            return 200, {"candlesticks": [{"end_period_ts": 5, "price": {"close": "0.3"}, "yes_bid": {"close": "0.2"},
                                           "yes_ask": {"close": "1.0"}, "volume": "9"}]}
        if path.endswith("candlesticks"):
            return 404, {}
        return 200, {"event": EVENT} if "/events/" in path else {"market": KALSHI}
    serve(monkeypatch, answer)
    assert asyncio.run(kalshi.fetch_history("KXT-1")) == [{"t": 5, "price": 0.3, "bid": 0.2, "ask": None, "volume": 9.0}]


def test_polymarket_history_reads_every_page(monkeypatch):
    def answer(path, params):
        if "prices-history" not in path:
            return 200, POLY
        assert params["token_id"] == "11"
        last = "cursor" in params
        return 200, {"data": [{"timestamp": 2 if last else 1, "price": 0.4}],
                     "pagination": {"has_more": not last, "next_cursor": None if last else "next"}}
    serve(monkeypatch, answer)
    assert [p["t"] for p in asyncio.run(polymarket.fetch_history("7"))] == [1, 2]


def test_unknown_market_is_none(monkeypatch):
    serve(monkeypatch, lambda path, params: (404, {}))
    for source in forecasts.SOURCES.values():
        assert asyncio.run(source.fetch_market("X")) is None and asyncio.run(source.fetch_history("X")) is None


def test_estimates_are_refused_when_they_cannot_count():
    for bad in (dict(market=market(status="closed"), probability=0.5), dict(market=market(), probability=1.2),
                dict(market=market(), probability=float("nan"))):
        with pytest.raises(ValueError):
            forecasts.log("kalshi", forecaster="me", **bad)
    assert forecasts.scores() == {}


def test_brier_skill_and_calibration(monkeypatch):
    """Prophet Arena's own example: 0.8 and 0.3 where the first happened, against a market at 0.6 and 0.5."""
    forecasts.log("kalshi", market("A", "E", 0.59, 0.61), 0.8, "me")
    forecasts.log("kalshi", market("B", "E", 0.49, 0.51), 0.3, "me")
    assert settle(monkeypatch, A=1.0, B=0.0) == (2, [])
    s = forecasts.scores()["me"]
    assert s["brier"] == 0.065 and s["events"] == 1
    assert s["vsMarket"]["marketBrier"] == 0.205 and s["vsMarket"]["skill"] == 0.14
    assert s["vsMarket"]["standardError"] is None                    # one event says nothing about luck
    assert s["ece"] == 0.25


def test_events_count_equally_however_many_markets_they_have(monkeypatch):
    for i in range(9):
        forecasts.log("kalshi", market(f"A{i}", "BIG"), 0.0, "me")
    forecasts.log("kalshi", market("B", "SMALL"), 0.0, "me")
    settle(monkeypatch, B=1.0, **{f"A{i}": 0.0 for i in range(9)})
    assert forecasts.scores()["me"]["brier"] == 0.5


def test_only_the_latest_estimate_counts_and_forecasters_are_kept_apart(monkeypatch):
    for p, who in ((0.1, "me"), (0.2, "bot"), (0.9, "me")):
        forecasts.log("kalshi", market(), p, who)
    settle(monkeypatch, M1=1.0)
    assert [(r["forecaster"], r["probability"]) for r in forecasts.latest()] == [("me", 0.9), ("bot", 0.2)]
    s = forecasts.scores()
    assert s["me"]["brier"] == 0.01 and s["me"]["markets"] == 1 and s["bot"]["brier"] == 0.64


def test_no_comparison_without_a_usable_price(monkeypatch):
    assert forecasts.log("kalshi", market(bid=0.2, ask=0.6), 0.5, "me")["crowd"] is None
    settle(monkeypatch, M1=1.0)
    s = forecasts.scores()["me"]
    assert s["brier"] == 0.25 and s["vsMarket"] is None


def test_near_certain_markets_still_have_a_price():
    assert forecasts.crowd_price(market(bid=None, ask=0.02)) == 0.01 and forecasts.crowd_price(market(bid=0.98, ask=None)) == 0.99
    assert forecasts.crowd_price(market(bid=None, ask=0.5)) is None and forecasts.crowd_price(market(bid=None, ask=None)) is None


def test_listed_markets_without_a_price_have_none(monkeypatch):
    """Not 50 cents, which would look like a real price."""
    k = kalshi._normalize_market({"ticker": "X", "title": "Q"})
    assert (k["marketPrice"], k["spread"], k["priceMove24h"]) == (None, None, None)
    assert kalshi._normalize_market({**KALSHI, "yes_ask_dollars": "0"})["marketPrice"] == 41.0        # the last trade
    serve(monkeypatch, lambda path, params: (200, [{"id": 1, "question": "Q"}, {**POLY, "spread": 0.02}]))
    empty, priced = asyncio.run(polymarket.fetch_markets())
    assert (empty["marketPrice"], empty["spread"], empty["priceMove24h"]) == (None, None, None)
    assert (priced["marketPrice"], priced["spread"]) == (40.0, 2.0)


def test_waits_and_retries_when_told_to_slow_down(monkeypatch):
    monkeypatch.setattr(retry, "WAITS", (0, 0))
    seen = []
    serve(monkeypatch, lambda path, params: (seen.append(path), (429, {}) if len(seen) < 3 else (200, POLY))[1])
    assert asyncio.run(polymarket.fetch_market("7"))["id"] == "7" and len(seen) == 3


def test_void_and_failed_markets(monkeypatch):
    for m in ("TIE", "DOWN", "LATER"):
        forecasts.log("kalshi", market(m, m), 0.5, "me")
    settled, failed = settle(monkeypatch, TIE=0.5, DOWN=httpx.ConnectError("x"))
    s = forecasts.scores()["me"]
    assert settled == 1 and failed == ["kalshi DOWN: ConnectError"]
    assert (s["void"], s["waiting"], s["markets"], s["brier"]) == (1, 2, 0, None)


QUAD = {"type": "quadratic", "multiplier": 1}
BOOK = {"yes": [(0.50, 100), (0.60, 1000)], "no": [(0.52, 1000)]}


def test_published_fee_tables():
    """100 contracts: Polymarket's own table, and Kalshi's 0.07 x P x (1 - P)."""
    poly = {"type": "x", "rate": 0.05, "exponent": 1, "takerOnly": True}
    fee = lambda *a, **k: round(100 * costs.fee_per_contract(*a, **k), 4)
    assert [round(fee("polymarket", poly, p), 2) for p in (0.10, 0.30, 0.50, 0.70)] == [0.45, 1.05, 1.25, 1.05]
    assert fee("polymarket", {"type": None}, 0.5) == 0 and fee("polymarket", poly, 0.5, maker=True) == 0
    assert fee("kalshi", QUAD, 0.5) == 1.75 and fee("kalshi", QUAD, 0.5, maker=True) == 0
    assert fee("kalshi", {"type": "quadratic_with_maker_fees", "multiplier": 1}, 0.5, maker=True) == 0.4375
    assert fee("kalshi", {"type": "quadratic", "multiplier": 0.5}, 0.5) == 0.875


def test_unknown_fees_are_not_guessed():
    for source, fees in (("kalshi", {"type": "flat", "multiplier": 1}), ("polymarket", {"type": "new"})):
        with pytest.raises(costs.UnknownFees):
            costs.buy(source, fees, BOOK, "yes", 10)


def test_buying_walks_up_the_book():
    t = costs.buy("polymarket", {"type": None}, BOOK, "yes", 110)
    assert (t["contracts"], t["cost"], t["slippage"], t["filled"]) == (200, 110, 10, True)          # 100 at .50, 100 at .60
    assert t["breakEven"] == t["averagePrice"] == 0.55
    thin = costs.buy("polymarket", {"type": None}, BOOK, "yes", 10_000)
    assert thin["contracts"] == 1100 and not thin["filled"]
    assert costs.buy("polymarket", {"type": None}, {"yes": [], "no": []}, "yes", 10) is None


def test_the_stake_includes_fees():
    t = costs.buy("kalshi", QUAD, BOOK, "yes", 50)
    assert t["cost"] <= 50 and t["contracts"] == 96.61 and t["filled"]           # 50c + 1.75c each
    assert t["breakEven"] == pytest.approx(0.5175, abs=1e-5)


def test_books_from_both_sites():
    k = kalshi.normalize_book({"yes_dollars": [["0.1000", "5"], ["0.4800", "7"]], "no_dollars": [["0.5000", "9"]]})
    p = polymarket.normalize_book({"bids": [{"price": "0.1", "size": "5"}, {"price": "0.48", "size": "7"}],
                                   "asks": [{"price": "0.9", "size": "1"}, {"price": "0.5", "size": "9"}]})
    assert k == {"yes": [(0.5, 9)], "no": [(0.52, 7), (0.9, 5)]} and p == {"yes": [(0.5, 9), (0.9, 1)], "no": [(0.52, 7), (0.9, 5)]}
    assert costs.middle(k, "yes") == 0.49 and costs.middle(k, "no") == 0.51


def test_no_paper_trade_when_costs_eat_the_advantage():
    """51% beats the 50c price, but not the 51.75c it costs with the fee."""
    assert forecasts.paper_trade("kalshi", market(), BOOK, 0.51) is None
    yes, no = forecasts.paper_trade("kalshi", market(), BOOK, 0.55), forecasts.paper_trade("kalshi", market(), BOOK, 0.30)
    assert yes["side"] == "yes" and yes["contracts"] == 100                      # stops before the 60c level
    assert no["side"] == "no" and no["cost"] <= 100


def test_paper_profit_after_costs(monkeypatch):
    fee_free = {**market("A"), "fees": {"type": None}}
    forecasts.log("polymarket", fee_free, 0.55, "me", book=BOOK)                 # 100 yes at 50c
    forecasts.log("polymarket", {**fee_free, "id": "B"}, 0.55, "me", book=BOOK)
    forecasts.log("polymarket", {**fee_free, "id": "C"}, 0.49, "me", book=BOOK)  # no trade

    async def fetch(market_id):
        return market(market_id, settled={"A": 1.0, "B": 0.5, "C": 0.0}[market_id])
    monkeypatch.setattr(polymarket, "fetch_market", fetch)
    asyncio.run(forecasts.resolve())
    p = forecasts.scores()["me"]["paper"]
    assert (p["trades"], p["staked"], p["profit"], p["return"], p["fees"]) == (2, 100, 50, 0.5, 0)
    assert p["spread"] == 2.0                                                    # 1c from the middle on 200 contracts


def test_a_journal_from_before_paper_trades_still_works(monkeypatch):
    forecasts.DB.parent.mkdir()
    old = sqlite3.connect(forecasts.DB)
    old.execute(forecasts.SCHEMA)
    old.execute("INSERT INTO forecasts (made_at, forecaster, source, market, event, question, rules, probability, crowd, settled_value) "
                "VALUES ('t','me','kalshi','OLD','E0','Q','R',0.8,0.6,1.0)")
    old.commit(); old.close()
    forecasts.log("kalshi", market(), 0.55, "me", book=BOOK)
    s = forecasts.scores()["me"]
    assert s["markets"] == 1 and s["waiting"] == 1 and s["paper"] is None


def test_several_first_requests_at_once():
    def first(_):
        start.wait()
        return forecasts.latest()
    for _ in range(20):
        start = threading.Barrier(8)
        with ThreadPoolExecutor(8) as pool:
            assert list(pool.map(first, range(8))) == [[]] * 8
        forecasts.DB.unlink()


def test_api(monkeypatch):
    monkeypatch.setattr(retry, "WAITS", ())
    from fastapi.testclient import TestClient
    import main
    client = TestClient(main.app)
    serve(monkeypatch, lambda path, params: (404, {}) if "missing" in path else (500, {}))
    assert client.get("/api/markets/kalshi/missing").status_code == 404
    assert client.get("/api/markets/kalshi/broken/history").status_code == 502
    assert client.get("/api/markets/other/X").status_code == 422
    assert client.get("/api/markets/kalshi/a%20b").status_code == 422
    assert client.get("/api/forecasts/scores").json() == {} and client.get("/api/forecasts").json() == {"forecasts": []}
