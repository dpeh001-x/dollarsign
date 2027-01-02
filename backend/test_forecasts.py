"""Offline tests: market details, price history, the forecast log and its scores.

Run:
    pytest test_forecasts.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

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
            "status": status, "settledAt": settled}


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
    s = forecasts.scores()
    assert s["me"]["brier"] == 0.01 and s["me"]["markets"] == 1 and s["bot"]["brier"] == 0.64


def test_no_comparison_without_a_usable_price(monkeypatch):
    assert forecasts.log("kalshi", market(bid=0.2, ask=0.6), 0.5, "me") is None
    settle(monkeypatch, M1=1.0)
    s = forecasts.scores()["me"]
    assert s["brier"] == 0.25 and s["vsMarket"] is None


def test_near_certain_markets_still_have_a_price():
    assert forecasts.crowd_price(market(bid=None, ask=0.02)) == 0.01 and forecasts.crowd_price(market(bid=0.98, ask=None)) == 0.99
    assert forecasts.crowd_price(market(bid=None, ask=0.5)) is None and forecasts.crowd_price(market(bid=None, ask=None)) is None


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
    assert client.get("/api/forecasts/scores").json() == {}
