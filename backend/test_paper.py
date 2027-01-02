"""Offline tests for the paper account's guardrails.

Run:
    pytest test_paper.py
"""
from __future__ import annotations

import asyncio
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import forecasts
import paper
from adapters import kalshi


class Site:
    """A fake Kalshi where every market has the same price."""

    def __init__(self):
        self.ask, self.quote, self.status, self.size, self.error, self.settled = 0.50, None, "open", 10_000, None, {}

    def market(self, id):
        quote = self.quote or self.ask
        return {"id": id, "event": id.split("-")[0], "question": f"Q {id}", "outcome": "Yes", "rules": "R", "bid": quote - 0.02,
                "ask": quote, "status": self.status, "settledAt": self.settled.get(id), "fees": {"type": "quadratic", "multiplier": 0}}

    async def fetch_market(self, id):
        if self.error:
            raise self.error
        return self.market(id)

    async def fetch_book(self, id):
        return {"yes": [(self.ask, self.size)], "no": [(round(1.02 - self.ask, 4), self.size)]}


@pytest.fixture
def site(tmp_path, monkeypatch):
    fake = Site()
    monkeypatch.setattr(forecasts, "DB", tmp_path / "forecasts.db")
    monkeypatch.setattr(kalshi, "fetch_market", fake.fetch_market)
    monkeypatch.setattr(kalshi, "fetch_book", fake.fetch_book)
    return fake


def propose(site, id="A-1", stake=100, probability=0.7):
    forecasts.log("kalshi", site.market(id), probability, "me")
    return asyncio.run(paper.propose("kalshi", id, "me", stake))["id"]


def fill(order):
    return asyncio.run(paper.fill(order, asyncio.run(paper.preview(order))))


def refused(call, *args, **kwargs):
    with pytest.raises(paper.Refused) as e:
        call(*args, **kwargs)
    return str(e.value)


def test_a_proposal_spends_nothing_until_it_is_approved(site):
    order = propose(site)
    assert paper.status()["atRisk"] == 0 and len(paper.status()["proposed"]) == 1
    fill(order)
    s = paper.status()
    assert s["atRisk"] == 100 and s["open"][0]["contracts"] == 200 and s["proposed"] == []
    assert "already filled" in refused(fill, order)


def test_caps(site):
    assert "cap per trade" in refused(propose, site, stake=101)
    fill(propose(site, "A-1"))
    assert "cap per market" in refused(propose, site, "A-1", stake=1)
    fill(propose(site, "A-2"))
    assert "cap per event" in refused(propose, site, "A-3", stake=1)
    for i in range(8):
        fill(propose(site, f"B{i}-1"))
    assert "cap per account" in refused(propose, site, "C-1", stake=1)
    assert paper.status()["atRisk"] == paper.LIMITS["account"]


def test_caps_are_checked_again_when_filling(site):
    """Each of three proposals fits alone, but the event has room for two."""
    orders = [propose(site, f"A-{i}") for i in range(3)]
    shown = [asyncio.run(paper.preview(o)) for o in orders]
    for o, s in list(zip(orders, shown))[:2]:
        asyncio.run(paper.fill(o, s))
    assert "cap per event" in refused(lambda: asyncio.run(paper.fill(orders[2], shown[2])))
    assert paper.status()["atRisk"] == 200


def test_settled_trades_free_their_room(site):
    fill(propose(site))
    site.settled["A-1"] = 1.0
    asyncio.run(forecasts.resolve())
    s = paper.status()
    assert (s["atRisk"], s["settledTrades"], s["profit"]) == (0, 1, 100)
    assert [t["profit"] for t in s["settled"]] == [100] and s["open"] == []


def test_old_or_contradictory_prices_are_refused(site):
    market, book = site.market("A-1"), asyncio.run(site.fetch_book("A-1"))
    paper.check_prices(market, book, age=1)
    for bad in ((market, book, 60), ({**market, "ask": 0.60}, book, 1), ({**market, "bid": 0.30}, book, 1),
                (market, {"yes": [(0.5, 9)], "no": [(0.3, 9)]}, 1), (market, {"yes": [(1.5, 9)], "no": []}, 1)):
        with pytest.raises(paper.BadData):
            paper.check_prices(*bad)


def test_three_bad_readings_in_a_row_stop_trading(site):
    propose(site, "GOOD-1")
    site.error = httpx.ConnectError("down")
    for _ in range(2):
        refused(propose, site)
    site.error = None
    propose(site)                                                     # a good reading starts the count again
    assert paper.status()["stopped"] is None
    site.quote = 0.60
    for _ in range(3):
        assert "disagree" in refused(propose, site)
    site.quote = None
    assert "stopped" in refused(propose, site)                        # good prices do not lift the stop
    paper.resume()
    propose(site)


def test_losing_too_much_in_a_day_stops_trading(site):
    for id in ("A-1", "B-1"):
        fill(propose(site, id))
        site.settled[id] = 0.0
    waiting = propose(site, "C-1")
    shown = asyncio.run(paper.preview(waiting))
    asyncio.run(forecasts.resolve())
    assert "lost $200.00" in refused(lambda: asyncio.run(paper.fill(waiting, shown)))      # also for trades already shown
    assert "lost $200.00" in paper.status()["stopped"]
    paper.resume()
    propose(site, "D-1")                                              # losses from before the restart do not count again


def test_stopping_by_hand_blocks_trades_waiting_for_approval(site):
    order = propose(site)
    paper.stop("holiday")
    assert "holiday" in refused(fill, order) and "holiday" in refused(propose, site, "B-1")
    assert paper.status()["atRisk"] == 0


def test_a_price_that_moves_while_deciding_is_not_filled(site):
    order = propose(site)
    shown = asyncio.run(paper.preview(order))
    site.ask = 0.53
    assert "moved" in refused(lambda: asyncio.run(paper.fill(order, shown)))
    site.ask = 0.75
    assert "no longer pays" in refused(lambda: asyncio.run(paper.preview(order)))


def test_old_proposals_expire(site, monkeypatch):
    order = propose(site)
    monkeypatch.setattr(paper, "PROPOSAL_LIFE", timedelta(seconds=0))
    assert "propose it again" in refused(fill, order)


def test_no_trade_without_an_estimate_an_open_market_or_an_advantage(site):
    assert "no estimate" in refused(lambda: asyncio.run(paper.propose("kalshi", "X-1", "me", 10)))
    assert "cheap enough" in refused(propose, site, probability=0.50)
    forecasts.log("kalshi", site.market("A-1"), 0.7, "me")
    site.status = "closed"
    assert "closed" in refused(lambda: asyncio.run(paper.propose("kalshi", "A-1", "me", 10)))
    assert paper.status()["stopped"] is None                          # a closed market is not bad data


def test_only_a_person_at_a_terminal_can_approve(site, monkeypatch, capsys):
    order = propose(site)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert paper.main(["approve", str(order)]) == 1 and "scripts cannot" in capsys.readouterr().err
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    for answer, at_risk in (("y", 0), ("", 0), ("yes", 100)):
        monkeypatch.setattr("builtins.input", lambda _: answer)
        assert paper.main(["approve", str(order)]) == 0 and paper.status()["atRisk"] == at_risk


def test_rejected_trades_cannot_be_filled(site):
    order = propose(site)
    paper.reject(order)
    assert "already rejected" in refused(fill, order)


def test_the_api_only_reads(site):
    from fastapi.testclient import TestClient
    import main
    client = TestClient(main.app)
    propose(site)
    assert len(client.get("/api/paper").json()["proposed"]) == 1
    assert client.post("/api/paper").status_code == 405
    assert all(r.methods <= {"GET", "HEAD"} for r in main.app.routes if hasattr(r, "methods") and r.methods)
