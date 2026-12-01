"""Weather tool: one 6-hourly ERA5 window for one site, ending at or before the tweet time.

Window: ``window_hours`` / ``step_hours`` steps (120 / 6 = 20). Step ends fall on 00, 06, 12 and 18 UTC; the
last one is the tweet time floored to ``step_hours``, so no value is from after the tweet. Each step is
built from the 6 hourly values stamped (end - 5 h) .. end, which cover the 6 hours ending at the step end
(an ERA5 accumulation at hour H covers the hour ending at H):
  sum          bands with ``agg: sum`` in weather.yaml (precipitation)
  mean         every other band, and wind speed and relative humidity (computed per hour first)
  wind_dir     direction of the mean wind vector (mean u, mean v) over the 6 hours
A step with any missing hour is missing.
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
DERIVED_AGG = {"wind_speed_ms": "mean", "rh_pct": "mean"}       # wind_dir_deg: from the mean u and v
CONVERT = {
    "none": lambda x: x,
    "K_to_C": lambda x: x - 273.15,
    "Pa_to_hPa": lambda x: x / 100.0,
    "m_to_mm": lambda x: x * 1000.0,
}


def window_hours(tweet_time_ms: int, n: int, step_hours: int = 1) -> list[int]:
    """The ``n`` hour stamps (epoch ms) ending at the tweet time floored to ``step_hours`` (UTC)."""
    step = step_hours * HOUR_MS
    end = tweet_time_ms - tweet_time_ms % step
    return [end - (n - 1 - i) * HOUR_MS for i in range(n)]


def aggregate(values: list, k: int, how: str) -> list:
    """Hourly series -> one value per ``k`` hours (sum or mean); None if any hour in the step is None."""
    out = []
    for i in range(0, len(values), k):
        xs = values[i:i + k]
        out.append(None if any(x is None for x in xs) else (sum(xs) if how == "sum" else sum(xs) / k))
    return out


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
    """Builds converted 6-hourly windows. ``backend`` must have ``fetch`` like GEEBackend."""

    def __init__(self, backend=None, cache=None, config: dict | None = None):
        self.cfg = config or load_config("weather.yaml")
        self.n = int(self.cfg["window_hours"])
        self.step = int(self.cfg.get("step_hours", 1))
        if self.n % self.step:
            raise ValueError("weather.yaml window_hours must be a multiple of step_hours")
        self.bands = list(self.cfg["bands"])
        if backend is None:
            project = self.cfg.get("gee_project")
            if not project:
                raise ValueError("weather.yaml gee_project is not set (your Google Cloud project ID for Earth Engine)")
            backend = GEEBackend(project, self.cfg["collection"], float(self.cfg["scale_m"]))
        self.backend, self.cache = backend, cache

    def window(self, site, tweet_time_ms: int) -> dict:
        """One window for ``site``: step series (converted, aggregated, derived; minus ``inputs_only``),
        step end stamps, and missing step counts."""
        hours = window_hours(tweet_time_ms, self.n, self.step)
        geometry = site_geometry(site)
        key = {"collection": self.cfg["collection"], "scale_m": self.cfg["scale_m"], "bands": self.bands,
               "geometry": geometry, "start_ms": hours[0], "end_ms": hours[-1]}

        def fetch():
            return self.backend.fetch(geometry, hours[0], hours[-1], self.bands)

        raw = self.cache.cached_tool("era5", key, fetch) if self.cache is not None else fetch()
        by_time = {t: i for i, t in enumerate(raw["times"])}
        hourly, agg = {}, {}
        for band, spec in self.cfg["bands"].items():
            name, conv = spec[0], spec[1]
            col = raw["values"].get(band, [])
            f = CONVERT[conv]
            hourly[name] = [None if (i := by_time.get(h)) is None or col[i] is None else f(col[i])
                            for h in hours]
            agg[name] = spec[2] if len(spec) > 2 else "mean"
        derived = derive(hourly)
        k = self.step
        values = {name: aggregate(col, k, agg[name]) for name, col in hourly.items()}
        for name, how in DERIVED_AGG.items():
            values[name] = aggregate(derived[name], k, how)
        u, v = aggregate(hourly["u10_ms"], k, "mean"), aggregate(hourly["v10_ms"], k, "mean")
        values["wind_dir_deg"] = [None if a is None or b is None else wind_dir_deg(a, b) for a, b in zip(u, v)]
        for name in self.cfg.get("inputs_only", []):
            values.pop(name, None)
        missing = {k_: sum(x is None for x in col) for k_, col in values.items() if any(x is None for x in col)}
        ends = hours[k - 1::k]
        return {"start_ms": ends[0], "end_ms": ends[-1], "n_steps": len(ends), "step_hours": k,
                "values": values, "missing": missing, "complete": not missing}
