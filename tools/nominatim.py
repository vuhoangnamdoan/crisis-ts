"""OpenStreetMap Nominatim client: island outlines (GeoNames has no island shapes).

Usage policy: at most 1 request per second, an identifying User-Agent (generic, no personal data),
results cached. Every response is stored in the ``tool_calls`` cache, so a place is asked only once.
"""

from __future__ import annotations

import time

import requests

from ..cache import Cache
from .download import USER_AGENT

BASE_URL = "https://nominatim.openstreetmap.org"


class Nominatim:
    def __init__(self, cache: Cache, base_url: str = BASE_URL, min_interval_s: float = 1.0,
                 session=None, retries: int = 3, sleep=time.sleep, clock=time.monotonic):
        self.cache = cache
        self.base_url = base_url.rstrip("/")
        self.min_interval_s = min_interval_s
        self.session = session or requests.Session()
        self.retries = retries
        self._sleep, self._clock = sleep, clock
        self._last = -1e9

    def _get(self, path: str, params: dict) -> list:
        for attempt in range(self.retries + 1):
            wait = self.min_interval_s - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
            self._last = self._clock()
            try:
                r = self.session.get(f"{self.base_url}/{path}", params=params, timeout=60,
                                     headers={"User-Agent": USER_AGENT})
                if r.status_code < 500 and r.status_code != 429:
                    r.raise_for_status()
                    return r.json()
            except (requests.ConnectionError, requests.Timeout):
                pass
            if attempt < self.retries:
                self._sleep(2 ** (attempt + 1))
        raise RuntimeError(f"Nominatim {path} failed after {self.retries + 1} attempts: {params}")

    def search(self, q: str, countrycodes: list[str], polygon: bool = True, limit: int = 5) -> list[dict]:
        params = {"q": q, "format": "jsonv2", "limit": limit, "addressdetails": 1,
                  "countrycodes": ",".join(sorted(c.lower() for c in countrycodes))}
        if polygon:
            params["polygon_geojson"] = 1
        return self.cache.cached_tool("nominatim_search", params, lambda: self._get("search", params))
