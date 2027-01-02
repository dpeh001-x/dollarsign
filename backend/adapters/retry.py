"""GET that waits and tries again when a site says "too many requests" or is briefly down."""
import asyncio
from typing import Any

import httpx

RETRY_STATUS = {429, 502, 503, 504}
WAITS = (1.0, 2.0, 4.0)
LONGEST_WAIT = 10.0


async def get(client: httpx.AsyncClient, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    for wait in WAITS:
        resp = await client.get(url, params=params)
        if resp.status_code not in RETRY_STATUS:
            return resp
        asked = resp.headers.get("Retry-After", "")
        await asyncio.sleep(min(float(asked), LONGEST_WAIT) if asked.isdigit() else wait)
    return await client.get(url, params=params)
