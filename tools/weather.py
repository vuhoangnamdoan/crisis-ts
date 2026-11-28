"""Weather tool: one hourly ERA5 window for one site, ending at the tweet hour.

Window: ``window_hours`` hourly steps. The last step is the tweet time floored to the hour, so no
value is from after the tweet (an ERA5 accumulation at hour H covers the hour ending at H).
Area: tier A = the ERA5 cell at the site point; tier B = mean over the site's outline (Earth Engine's
``reduceRegion`` mean, which weights cells by the share of the outline they cover).

Source: ERA5 hourly on Google Earth Engine (config/weather.yaml). The Earth Engine client is imported
only when a real fetch is made, so tests run with a fake backend and no network. Every fetch is cached
in ``tool_calls`` under the tool name ``era5``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from ..store import load_config

HOUR_MS = 3_600_000
CONVERT = {
    "none": lambda x: x,
    "K_to_C": lambda x: x - 273.15,
    "Pa_to_hPa": lambda x: x / 100.0,
    "m_to_mm": lambda x: x * 1000.0,
}


def window_hours(tweet_time_ms: int, n: int) -> list[int]:
    """The ``n`` hour stamps (epoch ms) ending at the tweet time floored to the hour."""
    end = tweet_time_ms - tweet_time_ms % HOUR_MS
    return [end - (n - 1 - i) * HOUR_MS for i in range(n)]


def relative_humidity(t_c: float, td_c: float) -> float:
    """RH (%) from temperature and dew point (deg C), Magnus form with the Alduchov-Eskridge (1996)
    constants a = 17.625, b = 243.04."""
    a, b = 17.625, 243.04
    return 100.0 * math.exp(a * td_c / (b + td_c) - a * t_c / (b + t_c))


def wind_dir_deg(u: float, v: float) -> float:
    """Meteorological direction the wind blows from (0 = north, 90 = east)."""
    return math.degrees(math.atan2(-u, -v)) % 360.0


def derive(values: dict[str, list]) -> dict[str, list]:
    """Derived series from the stored ones; None where an input is None."""
    def zip_map(fn, *cols):
        return [None if any(x is None for x in xs) else fn(*xs) for xs in zip(*cols)]
    u, v = values["u10_ms"], values["v10_ms"]
    return {
        "wind_speed_ms": zip_map(lambda a, b: math.hypot(a, b), u, v),
        "wind_dir_deg": zip_map(wind_dir_deg, u, v),
        "rh_pct": zip_map(relative_humidity, values["t2m_c"], values["d2m_c"]),
    }


SIMPLIFY_DEG = 0.001        # ~100 m; far below the ~28 km ERA5 cell, keeps Earth Engine requests small


def site_geometry(site) -> dict:
    """GeoJSON geometry of a site: its point (tier A) or its saved outline (tier B), simplified."""
    if site.tier == "B":
        if not site.shape_ref:
            raise ValueError(f"tier B site {site.site_id} has no shape_ref")
        from shapely.geometry import mapping, shape
        geom = shape(json.loads(Path(site.shape_ref).read_text())["geometry"])
        return json.loads(json.dumps(mapping(geom.simplify(SIMPLIFY_DEG, preserve_topology=True))))
    return {"type": "Point", "coordinates": [site.lon, site.lat]}


class GEEBackend:
    """Fetch raw band values from Earth Engine. One request per window (``window_hours`` images)."""

    def __init__(self, project: str, collection: str, scale_m: float):
        import ee                                          # earthengine-api, imported only here
        ee.Initialize(project=project)
        self.ee, self.collection, self.scale = ee, collection, scale_m

    def fetch(self, geometry: dict, start_ms: int, end_ms: int, bands: list[str]) -> dict:
        """Mean of each band over ``geometry`` for every image with start_ms <= t <= end_ms.
        Returns {"times": [ms, ...], "values": {band: [float | None, ...]}} sorted by time."""
        ee = self.ee
        geom = ee.Geometry(geometry)
        ic = (ee.ImageCollection(self.collection)
              .filterDate(ee.Date(start_ms), ee.Date(end_ms + 1))
              .select(bands))

        def one(img):
            stats = img.reduceRegion(reducer=ee.Reducer.mean(), geometry=geom, scale=self.scale,
                                     maxPixels=1e9)
            return ee.Feature(None, stats).set("t", img.get("system:time_start"))

        feats = ic.map(one).getInfo()["features"]
        rows = sorted((f["properties"] for f in feats), key=lambda p: p["t"])
        return {"times": [int(p["t"]) for p in rows],
                "values": {b: [p.get(b) for p in rows] for b in bands}}


class ERA5:
    """Builds converted, complete hourly windows. ``backend`` must have ``fetch`` like GEEBackend."""

    def __init__(self, backend=None, cache=None, config: dict | None = None):
        self.cfg = config or load_config("weather.yaml")
        self.n = int(self.cfg["window_hours"])
        self.bands = list(self.cfg["bands"])
        if backend is None:
            project = self.cfg.get("gee_project")
            if not project:
                raise ValueError("weather.yaml gee_project is not set (your Google Cloud project ID for Earth Engine)")
            backend = GEEBackend(project, self.cfg["collection"], float(self.cfg["scale_m"]))
        self.backend, self.cache = backend, cache

    def window(self, site, tweet_time_ms: int) -> dict:
        """One window for ``site``: hour stamps, converted and derived series (minus ``inputs_only``), and
        missing counts."""
        hours = window_hours(tweet_time_ms, self.n)
        geometry = site_geometry(site)
        key = {"collection": self.cfg["collection"], "scale_m": self.cfg["scale_m"], "bands": self.bands,
               "geometry": geometry, "start_ms": hours[0], "end_ms": hours[-1]}

        def fetch():
            return self.backend.fetch(geometry, hours[0], hours[-1], self.bands)

        raw = self.cache.cached_tool("era5", key, fetch) if self.cache is not None else fetch()
        by_time = {t: i for i, t in enumerate(raw["times"])}
        values = {}
        for band, (name, conv) in self.cfg["bands"].items():
            col = raw["values"].get(band, [])
            f = CONVERT[conv]
            values[name] = [None if (i := by_time.get(h)) is None or col[i] is None else f(col[i])
                            for h in hours]
        values.update(derive(values))
        for name in self.cfg.get("inputs_only", []):
            values.pop(name, None)
        missing = {k: sum(x is None for x in v) for k, v in values.items() if any(x is None for x in v)}
        return {"start_ms": hours[0], "end_ms": hours[-1], "n_hours": self.n, "values": values,
                "missing": missing, "complete": not missing}
