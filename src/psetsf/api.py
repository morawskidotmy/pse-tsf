"""Minimal client for the PSE Data API (``https://api.raporty.pse.pl/api``).

The API is an OData-flavoured JSON endpoint. Entities are addressed directly
(``/api/<entity>``) and support ``$filter``, ``$orderby``, ``$first`` and
cursor pagination via the ``nextLink`` field of each response.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

API_BASE = "https://api.raporty.pse.pl/api"
PAGE_SIZE = 1000
RETRIES = 4


class PSEApiError(RuntimeError):
    """Raised when the PSE API returns an unexpected response."""


def _get_json(url: str, timeout: float = 60.0) -> dict[str, Any]:
    headers = {"User-Agent": "pse-tsf/0.1 (+https://api.raporty.pse.pl)", "Accept": "application/json"}
    last_error: Exception | None = None
    for attempt in range(RETRIES):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            # 4xx are our fault (bad filter/params): no point retrying.
            if 400 <= exc.code < 500:
                raise PSEApiError(f"GET {url} failed with HTTP {exc.code}") from exc
            last_error = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = exc
        time.sleep(1.5 * (attempt + 1))
    raise PSEApiError(f"GET {url} failed after {RETRIES} attempts: {last_error}")


def page(
    entity: str,
    *,
    where: str | None = None,
    orderby: str = "dtime asc",
    first: int = PAGE_SIZE,
) -> dict[str, Any]:
    """Fetch one page of an entity."""
    params: dict[str, str | int] = {"$first": first, "$orderby": orderby}
    if where:
        params["$filter"] = where
    url = f"{API_BASE}/{entity}?{urllib.parse.urlencode(params)}"
    return _get_json(url)


def fetch(
    entity: str,
    *,
    where: str | None = None,
    orderby: str = "dtime asc",
    first: int = PAGE_SIZE,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch every record of ``entity`` matching ``where``, following ``nextLink``."""
    payload = page(entity, where=where, orderby=orderby, first=first)
    rows: list[dict[str, Any]] = list(payload.get("value", []))
    while payload.get("nextLink"):
        if max_rows is not None and len(rows) >= max_rows:
            break
        payload = _get_json(payload["nextLink"])
        rows.extend(payload.get("value", []))
    return rows[:max_rows] if max_rows else rows
