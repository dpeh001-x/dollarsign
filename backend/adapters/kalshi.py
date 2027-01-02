"""Kalshi adapter — public market discovery via the elections API.

Read-only market metadata (ticker, title, prices, volume, close_time) is
exposed without authentication. We fetch via the /events endpoint with
nested markets so each market arrives pre-categorized; this also avoids
the firehose of zero-volume sports player-prop tickers in /markets.
Trading and private user data require an API key + RSA-signed requests
(out of scope here).
"""
import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx

from adapters.retry import get

logger = logging.getLogger(__name__)

KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"

CATEGORY_MAP = {
    "Elections": "Politics",
    "Politics": "Politics",
    "Economics": "Economics",
    "Financials": "Economics",
    "Crypto": "Crypto",
    "Climate and Weather": "Climate",
    "Climate": "Climate",
    "Science and Technology": "Tech",
    "World": "Geopolitics",
    "Sports": "Sports",
    "Entertainment": "Culture",
    "Companies": "Tech",
    "Health": "Other",
}


def _category_from_ticker(ticker: str) -> str:
    if not ticker:
        return "Other"
    prefix = ticker.split("-", 1)[0].upper()
    mapping = {
        "PRES": "Politics",
        "GOV": "Politics",
        "SENATE": "Politics",
        "HOUSE": "Politics",
        "TRUMP": "Politics",
        "BIDEN": "Politics",
        "FED": "Economics",
        "CPI": "Economics",
        "GDP": "Economics",
        "JOBS": "Economics",
        "BTC": "Crypto",
        "ETH": "Crypto",
        "OIL": "Economics",
        "GAS": "Economics",
        "TEMP": "Climate",
        "NFL": "Sports",
        "NBA": "Sports",
        "MLB": "Sports",
    }
    return mapping.get(prefix, "Other")


async def fetch_markets(limit: int = 100, min_total_volume: float = 1000.0) -> list[dict[str, Any]]:
    """Fetch Kalshi markets via /events?with_nested_markets=true.

    Filters to non-trivial total volume (>=$1000 default), since 24h volume
    is sparse on prediction markets (action concentrates near resolution).
    Sorts by total volume descending.
    """
    collected: list[dict[str, Any]] = []
    cursor: str | None = None
    page_size = 200
    pages_seen = 0
    max_pages = 10

    async with httpx.AsyncClient(timeout=30.0) as client:
        while pages_seen < max_pages:
            params: dict[str, Any] = {
                "status": "open",
                "limit": page_size,
                "with_nested_markets": "true",
            }
            if cursor:
                params["cursor"] = cursor

            try:
                resp = await client.get(f"{KALSHI_API}/events", params=params)
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPStatusError as e:
                logger.error("Kalshi returned %d: %s", e.response.status_code, e.response.text[:200])
                break
            except httpx.HTTPError as e:
                logger.error("Kalshi network error: %s", e)
                break

            events = data.get("events", [])
            if not events:
                break

            for ev in events:
                ev_category = CATEGORY_MAP.get(ev.get("category") or "", ev.get("category") or "Other")
                for m in ev.get("markets", []):
                    try:
                        normalized = _normalize_market(m, category=ev_category)
                        if normalized["totalVolume"] >= min_total_volume:
                            collected.append(normalized)
                    except Exception as e:
                        logger.warning("Skipping Kalshi market %s: %s", m.get("ticker"), e)

            pages_seen += 1
            cursor = data.get("cursor")
            if not cursor:
                break

    collected.sort(key=lambda m: m["totalVolume"], reverse=True)
    return collected[:limit]


def _to_float(v: Any, default: float = 0.0) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _rounded(v: float | None) -> float | None:
    return None if v is None else round(v, 2)


def _normalize_market(m: dict[str, Any], category: str | None = None) -> dict[str, Any]:
    # Kalshi exposes prices as strings in dollars (e.g., "0.5500" = 55¢).
    # Convert to cents for consistency with Polymarket.
    yes_bid_d = _to_float(m.get("yes_bid_dollars"))
    yes_ask_d = _to_float(m.get("yes_ask_dollars"))
    last_d = _to_float(m.get("last_price_dollars"))
    prev_d = _to_float(m.get("previous_price_dollars"))

    if yes_bid_d and yes_ask_d:
        mid_price = (yes_bid_d + yes_ask_d) * 50  # avg dollars * 100
        spread = abs(yes_ask_d - yes_bid_d) * 100
    elif last_d:
        mid_price = last_d * 100
        spread = None
    else:
        mid_price = spread = None                           # nobody has quoted or traded: there is no price

    price_move_24h = (last_d - prev_d) * 100 if (last_d and prev_d) else None

    close_time = m.get("close_time")
    days_to_resolution: int | None = None
    if close_time:
        try:
            close_dt = datetime.fromisoformat(close_time.replace("Z", "+00:00"))
            days_to_resolution = max(0, (close_dt - datetime.now(timezone.utc)).days)
        except ValueError:
            pass

    ticker = m.get("ticker") or ""
    return {
        "id": ticker,
        "question": m.get("title") or "",
        "subtitle": m.get("subtitle"),
        "category": category or m.get("category") or _category_from_ticker(ticker),
        "source": "Kalshi",
        "marketPrice": _rounded(mid_price),
        "spread": _rounded(spread),
        "priceMove24h": _rounded(price_move_24h),
        "volumeUnit": "contracts",
        "volume": _to_float(m.get("volume_24h_fp")),
        "totalVolume": _to_float(m.get("volume_fp")),
        "liquidity": _to_float(m.get("liquidity_dollars")),
        "openInterest": _to_float(m.get("open_interest_fp")),
        "daysToResolution": days_to_resolution,
        "endDate": close_time,
        "ticker": ticker,
    }


# ─── One market: rules, outcome, price history ───

_STATUS = {"active": "open", "open": "open", "initialized": "unopened", "unopened": "unopened",
           "determined": "closed", "disputed": "closed", "amended": "closed", "settled": "settled", "finalized": "settled"}


async def fetch_market(market_id: str) -> dict[str, Any] | None:
    """One market with its rules, sources and outcome, or None if there is no such ticker."""
    async with httpx.AsyncClient(base_url=KALSHI_API, timeout=30.0) as client:
        resp = await get(client, f"/markets/{market_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        m = resp.json()["market"]
        resp = await get(client, f"/events/{m['event_ticker']}")
        resp.raise_for_status()
        event = resp.json()["event"]
        resp = await get(client, f"/series/{event['series_ticker']}")
        resp.raise_for_status()
        series = resp.json()["series"]
    return normalize_detail(m, event, series)


def normalize_detail(m: dict[str, Any], event: dict[str, Any], series: dict[str, Any]) -> dict[str, Any]:
    status = _STATUS.get(m.get("status") or "", "closed")
    value = m.get("settlement_value_dollars")
    fees = {"type": series.get("fee_type"), "multiplier": series.get("fee_multiplier")}
    if event.get("fee_type_override"):                      # one event can be priced differently from its series
        fees = {"type": event["fee_type_override"], "multiplier": event.get("fee_multiplier_override")}
    sources = event.get("settlement_sources") or series.get("settlement_sources") or []
    return {
        "id": m["ticker"],
        "source": "Kalshi",
        "event": m["event_ticker"],
        "question": m.get("title") or "",
        "outcome": m.get("yes_sub_title") or "Yes",
        "category": CATEGORY_MAP.get(event.get("category") or "", event.get("category") or "Other"),
        "rules": "\n\n".join(x for x in (m.get("rules_primary"), m.get("rules_secondary")) if x),
        "earlyClose": m.get("early_close_condition") or None,
        "resolutionSources": [{"name": s.get("name"), "url": s.get("url")} for s in sources],
        "termsUrl": series.get("contract_terms_url") or None,
        "status": status,
        "opensAt": m.get("open_time"),
        "closesAt": m.get("close_time"),
        "bid": _price(m.get("yes_bid_dollars")),
        "ask": _price(m.get("yes_ask_dollars")),
        "last": _price(m.get("last_price_dollars")),
        "settledAt": float(value) if status == "settled" and value not in (None, "") else None,
        "fees": fees,
    }


def _price(v: Any) -> float | None:
    """A price in dollars, or None when nobody is quoting (Kalshi sends 0 or 1 for an empty side)."""
    p = _to_float(v)
    return p if 0 < p < 1 else None


async def fetch_history(market_id: str, hourly: bool = False) -> list[dict[str, Any]] | None:
    """Prices at the end of each day since the market opened, or of each hour of
    the last 30 days. Oldest first; None if there is no such ticker."""
    async with httpx.AsyncClient(base_url=KALSHI_API, timeout=30.0) as client:
        resp = await get(client, f"/markets/{market_id}")
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        m = resp.json()["market"]
        end = int(time.time())
        opened = int(datetime.fromisoformat(m["open_time"].replace("Z", "+00:00")).timestamp())
        params = {"start_ts": max(opened, end - 30 * 86400) if hourly else opened, "end_ts": end,
                  "period_interval": 60 if hourly else 1440}
        if params["start_ts"] >= end:
            return []
        resp = await get(client, f"/events/{m['event_ticker']}")
        resp.raise_for_status()
        series = resp.json()["event"]["series_ticker"]
        resp = await get(client, f"/series/{series}/markets/{market_id}/candlesticks", params=params)
        if resp.status_code == 404 or (resp.is_success and not resp.json().get("candlesticks")):
            # Markets settled more than a month or so ago are kept in an archive.
            resp = await get(client, f"/historical/markets/{market_id}/candlesticks", params=params)
            if resp.status_code == 404:
                return []
        resp.raise_for_status()
        return normalize_history(resp.json().get("candlesticks") or [])


def normalize_history(candles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def close(side: dict[str, Any] | None) -> Any:          # the archive leaves "_dollars" off its field names
        return (side or {}).get("close_dollars", (side or {}).get("close"))

    return [
        {
            "t": c["end_period_ts"],
            "price": _price(close(c.get("price"))),          # None: nobody traded in this period
            "bid": _price(close(c.get("yes_bid"))),
            "ask": _price(close(c.get("yes_ask"))),
            "volume": _to_float(c.get("volume_fp", c.get("volume"))),
        }
        for c in candles
    ]


async def fetch_book(market_id: str) -> dict[str, list[tuple[float, float]]] | None:
    """What can be bought now on each side, cheapest first, or None if there is no such ticker."""
    async with httpx.AsyncClient(base_url=KALSHI_API, timeout=30.0) as client:
        resp = await get(client, f"/markets/{market_id}/orderbook")
    if resp.status_code == 404:
        return None
    resp.raise_for_status()
    return normalize_book(resp.json().get("orderbook_fp") or {})


def normalize_book(book: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """Kalshi lists only bids. Someone bidding 30c for No is offering Yes at 70c."""
    def offers(bids: list[list[str]] | None) -> list[tuple[float, float]]:
        return sorted((round(1 - float(price), 4), float(size)) for price, size in bids or [])

    return {"yes": offers(book.get("no_dollars")), "no": offers(book.get("yes_dollars"))}
