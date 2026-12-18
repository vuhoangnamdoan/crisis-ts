"""Wikipedia tool for Path 2: the text of the page that describes an event.

``lead(query)`` searches English Wikipedia (MediaWiki API, no key) and returns the best hit's title, URL
and plain-text article start (the first ``max_chars`` characters). The pipeline never lets a model choose the page: the
query comes from ``event_profiles.yaml`` (``wikipedia_title`` if set, else the event name in words), and
the chosen title is written to the output so a person can check it. Every fetch is cached in
``tool_calls`` under the tool name ``wikipedia``, so a rerun does not touch the network.
"""

from __future__ import annotations

import time

import requests

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "geoalign-research/0.1 (academic research pipeline)"     # generic: no personal details


class Wikipedia:
    def __init__(self, cache=None, max_chars: int = 6000, timeout_s: float = 30):
        self.cache, self.max_chars, self.timeout_s = cache, max_chars, timeout_s

    def _get(self, params: dict) -> dict:
        for attempt in range(5):                     # Wikipedia answers 429 when requests come too fast
            r = requests.get(API, params={**params, "format": "json", "formatversion": 2},
                             headers={"User-Agent": USER_AGENT}, timeout=self.timeout_s)
            if r.status_code != 429:
                r.raise_for_status()
                return r.json()
            time.sleep(float(r.headers.get("Retry-After", 2 ** attempt)))
        r.raise_for_status()
        return r.json()

    def _fetch(self, query: str) -> dict:
        hits = self._get({"action": "query", "list": "search", "srsearch": query, "srlimit": 1})
        found = hits["query"]["search"]
        if not found:
            return {"query": query, "title": None, "url": None, "text": ""}
        title = found[0]["title"]
        page = self._get({"action": "query", "prop": "extracts", "explaintext": 1, "redirects": 1,
                          "titles": title})["query"]["pages"][0]
        return {"query": query, "title": page["title"],
                "url": "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"),
                "text": page.get("extract", "")[: self.max_chars]}

    def lead(self, query: str) -> dict:
        """{"query", "title", "url", "text"}; ``title`` is None and ``text`` empty when nothing is found."""
        key = {"query": query, "max_chars": self.max_chars}
        if self.cache is not None:
            return self.cache.cached_tool("wikipedia", key, lambda: self._fetch(query))
        return self._fetch(query)
