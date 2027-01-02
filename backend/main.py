"""Oracle prediction platform — FastAPI backend.

Run locally:
    pip install -r requirements.txt
    cp .env.example .env  # then fill in Reddit credentials
    python main.py                # serves the page at http://localhost:8000 and opens it
"""
import asyncio
import logging
import threading
import webbrowser
from pathlib import Path as FilePath
from typing import Any

from dotenv import load_dotenv
import httpx
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

import costs  # noqa: E402
import forecasts  # noqa: E402
import paper  # noqa: E402
from adapters import kalshi, polymarket, reddit  # noqa: E402

logger = logging.getLogger(__name__)

app = FastAPI(title="Oracle Prediction Platform Backend", version="0.1")

app.add_middleware(
    CORSMiddleware,
    # Only pages on this computer: any other website could otherwise read your estimates.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


WEB = FilePath(__file__).resolve().parent / "web"


@app.get("/", include_in_schema=False)
def page() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/app.js", include_in_schema=False)
def page_script() -> FileResponse:
    return FileResponse(WEB / "app.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
async def status() -> dict[str, str]:
    return {"status": "ok", "service": "oracle-backend"}


@app.get("/api/markets")
async def get_markets(
    limit: int = Query(100, ge=1, le=500),
    sources: str = Query("polymarket,kalshi", description="comma-separated"),
) -> dict[str, Any]:
    """Fetch live markets from selected sources, run in parallel."""
    requested = {s.strip().lower() for s in sources.split(",") if s.strip()}

    tasks: dict[str, asyncio.Task] = {}
    if "polymarket" in requested:
        tasks["polymarket"] = asyncio.create_task(polymarket.fetch_markets(limit=limit))
    if "kalshi" in requested:
        tasks["kalshi"] = asyncio.create_task(kalshi.fetch_markets(limit=limit))

    results = await asyncio.gather(*tasks.values(), return_exceptions=True)

    markets: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    for source, result in zip(tasks.keys(), results):
        if isinstance(result, Exception):
            errors[source] = f"{type(result).__name__}: {result}"
            counts[source] = 0
        else:
            markets.extend(result)
            counts[source] = len(result)

    counts["total"] = len(markets)
    return {"markets": markets, "counts": counts, "errors": errors}


SourceName = Path(pattern="^(kalshi|polymarket)$")
MarketId = Path(pattern="^[A-Za-z0-9._-]{1,120}$")


async def _ask(source: str, call: Any) -> Any:
    try:
        found = await call
    except httpx.HTTPError as e:
        logger.warning("%s request failed: %s", source, e)
        raise HTTPException(502, f"{source} did not answer as expected")
    if found is None:
        raise HTTPException(404, f"no such market on {source}")
    return found


@app.get("/api/markets/{source}/{market_id}")
async def get_market(source: str = SourceName, market_id: str = MarketId) -> dict[str, Any]:
    """One market: its rules, what decides the outcome, current quotes, and the result once settled."""
    return await _ask(source, forecasts.SOURCES[source].fetch_market(market_id))


@app.get("/api/markets/{source}/{market_id}/history")
async def get_history(
    source: str = SourceName,
    market_id: str = MarketId,
    hourly: bool = Query(False, description="each hour of the last 30 days, not the whole life of the market"),
) -> dict[str, Any]:
    """Past prices, oldest first, in dollars for a contract that pays $1."""
    return {"points": await _ask(source, forecasts.SOURCES[source].fetch_history(market_id, hourly))}


@app.get("/api/markets/{source}/{market_id}/cost")
async def get_cost(
    source: str = SourceName,
    market_id: str = MarketId,
    side: str = Query("yes", pattern="^(yes|no)$"),
    stake: float = Query(100, gt=0, le=1_000_000, description="dollars, fees included"),
) -> dict[str, Any]:
    """What buying right now would cost, with spread, slippage and fees. Simulation only."""
    market = await _ask(source, forecasts.SOURCES[source].fetch_market(market_id))
    book = await _ask(source, forecasts.SOURCES[source].fetch_book(market_id))
    try:
        trade = costs.buy(source, market["fees"], book, side, stake) if market["status"] == "open" else None
    except costs.UnknownFees as e:
        raise HTTPException(501, str(e))
    return {"status": market["status"], "middle": costs.middle(book, side), "trade": trade}


@app.get("/api/forecasts")
def get_forecasts() -> dict[str, Any]:
    """Logged estimates, the latest per forecaster and market, newest first."""
    return {"forecasts": forecasts.latest()}


@app.get("/api/forecasts/scores")
def get_scores() -> dict[str, Any]:
    """Each forecaster's Brier score, next to the market's, and calibration."""
    return forecasts.scores()


@app.get("/api/paper")
def get_paper() -> dict[str, Any]:
    """The paper account: limits, open and proposed trades, and whether trading is stopped."""
    return paper.status()


@app.get("/api/sentiment")
async def get_sentiment(
    query: str | None = Query(None, description="optional keyword to search subs for"),
    limit: int = Query(30, ge=1, le=100),
) -> dict[str, Any]:
    """Recent Reddit posts with VADER sentiment scoring + aggregate."""
    posts = await reddit.fetch_recent_posts(query=query, limit=limit)

    if posts:
        agg = sum(p["sent"] for p in posts) / len(posts)
        positive = sum(1 for p in posts if p["sent"] > 0.3)
        negative = sum(1 for p in posts if p["sent"] < -0.3)
    else:
        agg = 0.0
        positive = 0
        negative = 0

    return {
        "feed": posts,
        "aggregate": round(agg, 3),
        "positive": positive,
        "negative": negative,
        "neutral": len(posts) - positive - negative,
        "count": len(posts),
        "source": "reddit",
        "configured": bool(posts) or _reddit_configured(),
    }


def _reddit_configured() -> bool:
    import os
    return bool(os.getenv("REDDIT_CLIENT_ID") and os.getenv("REDDIT_CLIENT_SECRET"))


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Quick check on each upstream API. Slow — useful for diagnostics, not polling."""
    poly_ok = False
    kalshi_ok = False
    reddit_ok = _reddit_configured()
    poly_count = 0
    kalshi_count = 0

    try:
        poly_markets = await polymarket.fetch_markets(limit=5)
        poly_ok = True
        poly_count = len(poly_markets)
    except Exception as e:
        logger.warning("Polymarket health check failed: %s", e)

    try:
        kalshi_markets = await kalshi.fetch_markets(limit=5)
        kalshi_ok = True
        kalshi_count = len(kalshi_markets)
    except Exception as e:
        logger.warning("Kalshi health check failed: %s", e)

    return {
        "polymarket": {"ok": poly_ok, "sample_count": poly_count},
        "kalshi": {"ok": kalshi_ok, "sample_count": kalshi_count},
        "reddit": {"configured": reddit_ok},
    }


if __name__ == "__main__":
    import uvicorn
    threading.Timer(1.5, webbrowser.open, ["http://localhost:8000"]).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)           # this computer only: the page has no login
