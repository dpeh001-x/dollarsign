"""Polymarket Gamma API adapter — public market data, no auth."""
import json
import logging
from datetime import datetime, timezone
from typing import Any

import httpx

from adapters.retry import get

logger = logging.getLogger(__name__)

GAMMA_API = "https://gamma-api.polymarket.com"
DATA_API = "https://data-api.polymarket.com/v2"
CLOB_API = "https://clob.polymarket.com"


def _normalize_category(raw: str | None) -> str:
    if not raw:
        return "Other"
    raw = raw.strip()
    mapping = {
        "Politics": "Politics",
        "Crypto": "Crypto",
        "Cryptocurrency": "Crypto",
        "Sports": "Sports",
        "Tech": "Tech",
        "Technology": "Tech",
        "Economics": "Economics",
        "Business": "Economics",
        "Finance": "Economics",
        "Geopolitics": "Geopolitics",
        "World": "Geopolitics",
        "Climate": "Climate",
        "Pop Culture": "Culture",
        "Culture": "Culture",
    }
    return mapping.get(raw, raw)


async def fetch_markets(limit: int = 100) -> list[dict[str, Any]]:
    """Fetch active, open Polymarket markets ordered by 24h volume."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{GAMMA_API}/markets",
            params={
                "active": "true",
                "closed": "false",
                "limit": limit,
                "order": "volume24hr",
                "ascending": "false",
            },
        )
        resp.raise_for_status()
        raw = resp.json()

    out: list[dict[str, Any]] = []
    for m in raw:
        try:
            prices_raw = m.get("outcomePrices") or "[]"
            prices = json.loads(prices_raw) if isinstance(prices_raw, str) else prices_raw
            yes_price = float(prices[0]) if prices else None

            end_iso = m.get("endDate")
            days_to_resolution: int | None = None
            if end_iso:
                try:
                    end_dt = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
                    days_to_resolution = max(0, (end_dt - datetime.now(timezone.utc)).days)
                except ValueError:
                    pass

            spread_raw = m.get("spread")
            spread = round(float(spread_raw) * 100, 2) if spread_raw is not None else None

            one_day_change = m.get("oneDayPriceChange")
            price_move_24h = round(float(one_day_change) * 100, 2) if one_day_change is not None else None

            out.append({
                "id": str(m.get("id") or m.get("conditionId") or ""),
                "question": m.get("question") or "",
                "category": _normalize_category(m.get("category")),
                "source": "Polymarket",
                "marketPrice": None if yes_price is None else round(yes_price * 100, 2),
                "spread": spread,
                "priceMove24h": price_move_24h,
                "volumeUnit": "dollars",
                "volume": float(m.get("volume24hr") or 0),
                "totalVolume": float(m.get("volumeNum") or 0),
                "liquidity": float(m.get("liquidity") or 0),
                "daysToResolution": days_to_resolution,
                "endDate": end_iso,
                "slug": m.get("slug"),
            })
        except Exception as e:
            logger.warning("Skipping Polymarket market %s: %s", m.get("id"), e)
            continue

    return out


# ─── One market: rules, outcome, price history ───

async def fetch_market(market_id: str) -> dict[str, Any] | None:
    """One market with its rules, sources and outcome, or None if there is no such id."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        m = await _get_market(client, market_id)
    return normalize_detail(m) if m else None


async def _get_market(client: httpx.AsyncClient, market_id: str) -> dict[str, Any] | None:
    resp = await get(client, f"{GAMMA_API}/markets/{market_id}")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return resp.json()


def _list(v: Any) -> list[Any]:
    """Gamma sends its lists as JSON text."""
    return json.loads(v) if isinstance(v, str) and v else v or []


def normalize_detail(m: dict[str, Any]) -> dict[str, Any]:
    """Prices and the settled value are those of the first outcome, usually "Yes"."""
    prices = [float(p) for p in _list(m.get("outcomePrices"))]
    # Short-lived markets never get a "resolved" status; their prices go to exactly 0 and 1.
    settled = bool(m.get("closed")) and bool(prices) and (
        m.get("umaResolutionStatus") == "resolved" or set(prices) == {0.0, 1.0})
    event = (m.get("events") or [{}])[0]
    source = m.get("resolutionSource") or event.get("resolutionSource")

    def price(key: str) -> float | None:
        p = float(m.get(key) or 0)
        return p if 0 < p < 1 else None

    return {
        "id": str(m["id"]),
        "source": "Polymarket",
        "event": str(event.get("id") or m["id"]),
        "question": m.get("question") or "",
        "outcome": (_list(m.get("outcomes")) or ["Yes"])[0],
        "category": _normalize_category(m.get("category")),
        "rules": m.get("description") or "",
        "earlyClose": None,
        "resolutionSources": [{"name": source, "url": source}] if source else [],
        "termsUrl": None,
        "status": "settled" if settled else "closed" if m.get("closed") or m.get("acceptingOrders") is False else "open",
        "opensAt": m.get("startDate"),
        "closesAt": m.get("endDate"),                       # when it is due to resolve; trading can go on after it
        "bid": price("bestBid"),
        "ask": price("bestAsk"),
        "last": price("lastTradePrice"),
        "settledAt": prices[0] if settled else None,
        "fees": {"type": m.get("feeType"), **(m.get("feeSchedule") or {})} if m.get("feesEnabled") else {"type": None},
    }


async def fetch_history(market_id: str, hourly: bool = False) -> list[dict[str, Any]] | None:
    """Prices twice a day since the market opened, or hourly for the last 30
    days. Oldest first; None if there is no such id. Polymarket gives one price
    per point, without bid, ask or volume."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        m = await _get_market(client, market_id)
        if m is None:
            return None
        tokens = _list(m.get("clobTokenIds"))
        if not tokens:
            return []
        params: dict[str, Any] = {"token_id": tokens[0], "interval": "1m" if hourly else "max",
                                  "bucket_seconds": 3600 if hourly else 43200}
        points: list[dict[str, Any]] = []
        for _ in range(20):
            resp = await get(client, f"{DATA_API}/prices-history", params=params)
            resp.raise_for_status()
            body = resp.json()
            points += body["data"]
            page = body.get("pagination") or {}
            if not (page.get("has_more") and page.get("next_cursor")):
                break
            params["cursor"] = page["next_cursor"]
    return [{"t": p["timestamp"], "price": float(p["price"]), "bid": None, "ask": None, "volume": None} for p in points]


async def fetch_book(market_id: str) -> dict[str, list[tuple[float, float]]] | None:
    """What can be bought now on each side, cheapest first, or None if there is
    no such id. "yes" is the first outcome, "no" the second."""
    async with httpx.AsyncClient(timeout=30.0) as client:
        m = await _get_market(client, market_id)
        if m is None:
            return None
        tokens = _list(m.get("clobTokenIds"))
        if not tokens:
            return {"yes": [], "no": []}
        resp = await get(client, f"{CLOB_API}/book", params={"token_id": tokens[0]})
        if resp.status_code == 404:                         # a market that no longer trades has no book
            return {"yes": [], "no": []}
        resp.raise_for_status()
    return normalize_book(resp.json())


def normalize_book(book: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """A bid of 30c for the first outcome can be taken by buying the second at 70c."""
    return {
        "yes": sorted((float(o["price"]), float(o["size"])) for o in book.get("asks") or []),
        "no": sorted((round(1 - float(o["price"]), 4), float(o["size"])) for o in book.get("bids") or []),
    }
