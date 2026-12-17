"""D4: generic adapters configured by a card. No source-specific code.

A card's ``adapter`` block (YAML), one of:

  type: csv                     # one file, or one file per id with "{id}" in the url
  layout: long | wide           # long: one row per date; wide: one column per date (e.g. JHU CSSE)
  url: https://...              # default url; a variable may give its own (wide files often hold one variable)
  date_col: Date                # long layout
  date_format: "%m/%d/%y"       # wide layout: how date column names are written (None = let pandas parse)

  type: socrata                 # Socrata SODA API
  domain: data.cdc.gov
  dataset_id: abcd-1234
  date_col: submission_date

  type: gee                     # Google Earth Engine image collection sampled at the anchor's point (scheme "point")
  project: my-gcp-project       # Earth Engine cloud project
  collection: ECMWF/ERA5/HOURLY
  scale_m: 27830
  chunk_days: 30                # days per request (Earth Engine returns at most 5000 features per call)
  (variables: [{name, band, convert: none|K_to_C|Pa_to_hPa|m_to_mm, agg: mean|sum}], or derive: wind_speed)

  type: tmas                    # FHWA TMAS hourly volumes at the nearest permanent count station (scheme "point")
  stations_url: https://services.arcgis.com/.../FeatureServer/0     # station locations (ArcGIS layer)
  domain: data.transportation.gov
  datasets: {2017: 354n-8ysa}   # one Socrata table per year
  radius_km: 25                 # no station that close -> not paired

  type: json_rest               # any JSON API with a url template; {id} {start} {end} {key} are filled
  url: https://...?series_id={id}&api_key={key}&file_type=json
  records_path: observations    # dot path to the list of records
  date_field: date

Every card also has:
  variables: [{name, column, url?, transform}]   transform: level | diff | log_return | log1p | log1p_diff
  id_match:
    scheme: ticker | iso2 | admin1 | admin2 | global
    in_url: true                 # the id is put into the url as {id} (one file per id)
    columns: {iso2_name: "Country/Region"}       # chain field -> source column (all must match)
    aliases: {"United States": "US"}             # our value -> source value
    aggregate: sum | first       # when several source rows match (e.g. provinces of one country)
    fixed_key: VIXCLS            # scheme "global": one series for every post
  key_env: FRED_API_KEY          # access "free_key" only; read from the environment, never stored

fetch(card, anchor, start, end) -> DataFrame indexed by date (datetime64, daily), one column per variable.
Cards with ``step_hours`` (sub-daily) are indexed by UTC step END time instead: the value at E covers (E - step, E].
"""

from __future__ import annotations

import io
import os
import re
import unicodedata

import numpy as np
import pandas as pd
import requests

from ..store import OUTPUTS_DIR

USER_AGENT = "tspair-research/0.1"
SOURCES_DIR = OUTPUTS_DIR / "sources"


class AdapterError(Exception):
    pass


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower().replace("&", " and ")
    s = re.sub(r"[^\w\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for suf in (" county", " parish", " borough", " census area", " municipality"):
        if s.endswith(suf):
            s = s[: -len(suf)].strip()
    return s


def http_get(url: str, timeout: float = 120, params: dict | None = None) -> bytes:
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
    if r.status_code >= 400:
        raise AdapterError(f"HTTP {r.status_code} for {url}")
    return r.content


def cached_download(url: str, cache) -> bytes:
    """Whole-file download, kept on disk under outputs/sources/ and listed in the tool cache."""
    import hashlib
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(url.encode()).hexdigest()[:24]
    path = SOURCES_DIR / name
    if path.exists():
        return path.read_bytes()
    data = http_get(url)
    path.write_bytes(data)
    if cache is not None:
        cache.put_tool("download", {"url": url}, {"file": name, "bytes": len(data),
                                                  "sha256": hashlib.sha256(data).hexdigest()})
    return data


def _key(card: dict) -> str:
    env = card.get("adapter", {}).get("key_env") or card.get("key_env")
    if not env:
        return ""
    v = os.environ.get(env, "")
    if not v:
        raise AdapterError(f"missing key: set {env} in the environment")
    return v


def anchor_value(card: dict, anchor: dict, field: str) -> str:
    """The value of a chain field (e.g. iso2_name) for this anchor, after the card's aliases."""
    if field in ("id", "ticker"):
        v = anchor["id"]
    else:
        v = (anchor.get("chain") or {}).get(field, anchor.get(field, ""))
    aliases = card.get("id_match", {}).get("aliases") or {}
    return aliases.get(v, v)


def _fill(url: str, card: dict, anchor: dict | None, start: str = "", end: str = "") -> str:
    m = card.get("id_match", {})
    ident = m.get("fixed_key") if m.get("scheme") == "global" else (anchor_value(card, anchor, "id") if anchor else "")
    out = url.replace("{id}", str(ident or "")).replace("{start}", start).replace("{end}", end)
    if "{key}" in out:
        out = out.replace("{key}", _key(card))
    return out


def _match_rows(df: pd.DataFrame, card: dict, anchor: dict) -> pd.DataFrame:
    m = card.get("id_match", {})
    if m.get("scheme") == "global" or m.get("in_url"):
        return df
    cols = m.get("columns") or {}
    if not cols:
        raise AdapterError("id_match.columns missing")
    mask = pd.Series(True, index=df.index)
    for field, col in cols.items():
        if col not in df.columns:
            raise AdapterError(f"column {col!r} not in source (has {list(df.columns)[:12]})")
        want = norm(anchor_value(card, anchor, field))
        if not want:
            raise AdapterError(f"anchor has no {field}")
        mask &= df[col].map(norm) == want
    return df[mask]


def _apply_filters(df: pd.DataFrame, card: dict) -> pd.DataFrame:
    for col, val in (card.get("adapter", {}).get("filters") or {}).items():
        if col in df.columns:
            df = df[df[col].fillna("").astype(str) == str(val)]
    return df


def _wide_to_series(rows: pd.DataFrame, date_format: str | None, aggregate: str) -> pd.Series:
    dates = {}
    for c in rows.columns:
        try:
            dates[c] = pd.to_datetime(c, format=date_format) if date_format else pd.to_datetime(c)
        except (ValueError, TypeError):
            continue
    if not dates:
        raise AdapterError("no date columns found in wide file")
    vals = rows[list(dates)].apply(pd.to_numeric, errors="coerce")
    s = vals.sum(axis=0, min_count=1) if aggregate == "sum" else vals.iloc[0]
    s.index = [dates[c] for c in s.index]
    return s.sort_index()


def _csv(card: dict, anchor: dict, cache) -> pd.DataFrame:
    a = card["adapter"]
    agg = card.get("id_match", {}).get("aggregate", "sum")
    out = {}
    for v in card["variables"]:
        url = _fill(v.get("url") or a["url"], card, anchor)
        df = pd.read_csv(io.BytesIO(cached_download(url, cache)), dtype=str, keep_default_na=False)
        df = _apply_filters(df, card)
        rows = _match_rows(df, card, anchor)
        if rows.empty:
            raise AdapterError(f"no rows for {anchor.get('id')}")
        if a.get("layout", "long") == "wide":
            out[v["name"]] = _wide_to_series(rows, a.get("date_format"), agg)
        else:
            d = pd.to_datetime(rows[a["date_col"]], errors="coerce")
            val = pd.to_numeric(rows[v["column"]], errors="coerce")
            s = pd.Series(val.values, index=d.values).dropna()
            s = s.groupby(level=0).sum() if agg == "sum" else s.groupby(level=0).first()
            out[v["name"]] = s.sort_index()
    return pd.DataFrame(out)


def _socrata(card: dict, anchor: dict, start: str, end: str, cache) -> pd.DataFrame:
    a = card["adapter"]
    m = card.get("id_match", {})
    where = [f"{a['date_col']} between '{start}T00:00:00' and '{end}T23:59:59'"]
    for field, col in (m.get("columns") or {}).items():
        val = anchor_value(card, anchor, field).replace("'", "''")
        where.append(f"{col} = '{val}'")
    url = f"https://{a['domain']}/resource/{a['dataset_id']}.csv"
    params = {"$where": " AND ".join(where), "$limit": 50000}
    key = {"url": url, "params": params}
    data = cache.cached_tool("socrata", key, lambda: http_get(url, params=params).decode()) if cache else \
        http_get(url, params=params).decode()
    df = pd.read_csv(io.StringIO(data), dtype=str, keep_default_na=False)
    if df.empty:
        raise AdapterError(f"no rows for {anchor.get('id')}")
    d = pd.to_datetime(df[a["date_col"]], errors="coerce")
    out = {}
    for v in card["variables"]:
        s = pd.Series(pd.to_numeric(df[v["column"]], errors="coerce").values, index=d.values).dropna()
        out[v["name"]] = s.groupby(level=0).sum().sort_index()
    return pd.DataFrame(out)


def _json_rest(card: dict, anchor: dict, start: str, end: str, cache) -> pd.DataFrame:
    a = card["adapter"]
    url = _fill(a["url"], card, anchor, start, end)
    safe_key = {"url": re.sub(r"(api_key|apikey|key|token)=[^&]+", r"\1=***", url)}
    fetch = lambda: http_get(url).decode()
    text = cache.cached_tool("json_rest", safe_key, fetch) if cache else fetch()
    import json
    obj = json.loads(text)
    for part in [p for p in a.get("records_path", "").split(".") if p]:
        obj = obj[part]
    df = pd.DataFrame(obj)
    if df.empty:
        raise AdapterError(f"no records for {anchor.get('id')}")
    d = pd.to_datetime(df[a["date_field"]], errors="coerce")
    out = {}
    for v in card["variables"]:
        out[v["name"]] = pd.Series(pd.to_numeric(df[v["column"]], errors="coerce").values, index=d.values).dropna()
    return pd.DataFrame(out).sort_index()


# ---------------------------------------------------------------- sub-daily point sources

HOUR = pd.Timedelta(hours=1)
CONVERT = {"none": lambda x: x, "K_to_C": lambda x: x - 273.15, "Pa_to_hPa": lambda x: x / 100.0,
           "m_to_mm": lambda x: x * 1000.0}


def _to_steps(hourly: pd.DataFrame, step_h: int, how: dict) -> pd.DataFrame:
    """Hourly values stamped at the END of their hour -> steps of ``step_h`` hours stamped at their end
    (00/06/12/18 for 6 h). A step with any missing hour is missing."""
    if step_h == 1:
        return hourly
    ends = hourly.index.ceil(f"{step_h}h")
    out = {}
    for c in hourly.columns:
        g = hourly[c].groupby(ends)
        v = g.sum(min_count=step_h) if how.get(c) == "sum" else g.mean()
        v[g.count() < step_h] = np.nan
        out[c] = v
    return pd.DataFrame(out)


def _gee(card: dict, anchor: dict, start: str, end: str, cache) -> pd.DataFrame:
    """ERA5-style hourly bands at the anchor point. Earth Engine stamps an hourly image at the start of its hour
    for instantaneous bands; accumulations at H cover the hour ending at H (as in geoalign tools/weather.py), so
    each image is stamped at system:time_start + 1 h and treated as the hour ending there."""
    a = card["adapter"]
    bands = sorted({v["band"] for v in card["variables"] if v.get("band")} |
                   ({"u_component_of_wind_10m", "v_component_of_wind_10m"}
                    if any(v.get("derive") == "wind_speed" for v in card["variables"]) else set()))
    geom = {"type": "Point", "coordinates": [anchor["lon"], anchor["lat"]]}
    t0 = pd.Timestamp(start) - pd.Timedelta(hours=int(card.get("step_hours", 1)))
    t1 = pd.Timestamp(end) + pd.Timedelta(days=1)
    rows = []
    step = pd.Timedelta(days=int(a.get("chunk_days", 30)))
    c0 = t0
    while c0 < t1:
        c1 = min(c0 + step, t1)
        key = {"collection": a["collection"], "scale_m": a["scale_m"], "bands": bands, "geometry": geom,
               "start": str(c0), "end": str(c1)}

        def call(c0=c0, c1=c1):
            import ee                                       # earthengine-api, only for real fetches
            if not getattr(_gee, "_init", False):
                ee.Initialize(project=a["project"])
                _gee._init = True
            g = ee.Geometry(geom)
            ic = ee.ImageCollection(a["collection"]).filterDate(str(c0.isoformat()), str(c1.isoformat())).select(bands)

            def one(img):
                st = img.reduceRegion(reducer=ee.Reducer.first(), geometry=g, scale=a["scale_m"])
                return ee.Feature(None, st).set("t", img.get("system:time_start"))
            feats = ic.map(one).getInfo()["features"]
            return [f["properties"] for f in feats]
        rows += cache.cached_tool("gee", key, call) if cache is not None else call()
        c0 = c1
    if not rows:
        raise AdapterError("no images in the span")
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df.pop("t"), unit="ms") + HOUR
    df = df[~df.index.duplicated()].sort_index()
    hourly, how = {}, {}
    for v in card["variables"]:
        if v.get("derive") == "wind_speed":
            hourly[v["name"]] = np.hypot(df["u_component_of_wind_10m"].astype(float),
                                         df["v_component_of_wind_10m"].astype(float))
        else:
            hourly[v["name"]] = df[v["band"]].astype(float).map(CONVERT[v.get("convert", "none")])
        how[v["name"]] = v.get("agg", "mean")
    full = pd.date_range(df.index.min().floor("D"), df.index.max().ceil("D"), freq="h")
    return _to_steps(pd.DataFrame(hourly).reindex(full), int(card.get("step_hours", 1)), how)


# FIPS state codes (TMAS volume files) and the main time zone of each state (TMAS hours are local time;
# states split across zones use their most populous zone, so a few stations are off by one hour).
STATE_FIPS = {"AL": 1, "AK": 2, "AZ": 4, "AR": 5, "CA": 6, "CO": 8, "CT": 9, "DE": 10, "DC": 11, "FL": 12, "GA": 13,
              "HI": 15, "ID": 16, "IL": 17, "IN": 18, "IA": 19, "KS": 20, "KY": 21, "LA": 22, "ME": 23, "MD": 24,
              "MA": 25, "MI": 26, "MN": 27, "MS": 28, "MO": 29, "MT": 30, "NE": 31, "NV": 32, "NH": 33, "NJ": 34,
              "NM": 35, "NY": 36, "NC": 37, "ND": 38, "OH": 39, "OK": 40, "OR": 41, "PA": 42, "RI": 44, "SC": 45,
              "SD": 46, "TN": 47, "TX": 48, "UT": 49, "VT": 50, "VA": 51, "WA": 53, "WV": 54, "WI": 55, "WY": 56,
              "PR": 72}
_E, _C, _M, _P = "America/New_York", "America/Chicago", "America/Denver", "America/Los_Angeles"
STATE_TZ = {**{s: _E for s in "CT DE DC FL GA IN KY ME MD MA MI NH NJ NY NC OH PA RI SC VT VA WV".split()},
            **{s: _C for s in "AL AR IL IA KS LA MN MS MO NE ND OK SD TN TX WI".split()},
            **{s: _M for s in "CO ID MT NM UT WY".split()}, "AZ": "America/Phoenix",
            **{s: _P for s in "CA NV OR WA".split()}, "AK": "America/Anchorage", "HI": "Pacific/Honolulu",
            "PR": "America/Puerto_Rico"}


def _stations(card: dict, cache) -> pd.DataFrame:
    a = card["adapter"]
    if getattr(_stations, "_df", None) is not None:
        return _stations._df
    import json
    rows, off = [], 0
    while True:
        url = (f"{a['stations_url']}/query?where=1%3D1&outFields=Station_Id,state,latitude,longitude"
               f"&returnGeometry=false&resultOffset={off}&resultRecordCount=2000&f=json")
        feats = json.loads(cached_download(url, cache))["features"]
        rows += [f["attributes"] for f in feats]
        if len(feats) < 2000:
            break
        off += 2000
    df = pd.DataFrame(rows).dropna(subset=["latitude", "longitude"])
    _stations._df = df
    return df


def nearest_stations(card: dict, lat: float, lon: float, cache, k: int = 5) -> list[tuple[dict, float]]:
    """Up to ``k`` stations nearest to the point, closest first, with their distance in km."""
    st = _stations(card, cache)
    la, lo = np.radians(st["latitude"].astype(float)), np.radians(st["longitude"].astype(float))
    p, q = np.radians(lat), np.radians(lon)
    d = 2 * 6371 * np.arcsin(np.sqrt(np.sin((la - p) / 2) ** 2 + np.cos(p) * np.cos(la) * np.sin((lo - q) / 2) ** 2))
    idx = np.argsort(d.to_numpy())[:k]
    return [(st.iloc[i].to_dict(), float(d.iloc[i])) for i in idx]


def _tmas(card: dict, anchor: dict, start: str, end: str, cache) -> pd.DataFrame:
    """Nearest station within radius_km that has rows in the span (a listed station may have no volumes that
    year, or a station ID that does not match the volume file); up to 5 stations are tried, closest first."""
    a = card["adapter"]
    near = [(s, km) for s, km in nearest_stations(card, anchor["lat"], anchor["lon"], cache)
            if km <= float(a.get("radius_km", 25))]
    if not near:
        raise AdapterError("no_station_within_radius")
    errs = []
    for stn, km in near:
        try:
            return _tmas_station(card, stn, km, start, end, cache)
        except AdapterError as exc:
            errs.append(str(exc))
    raise AdapterError("; ".join(errs)[:300])


def _tmas_station(card: dict, stn: dict, km: float, start: str, end: str, cache) -> pd.DataFrame:
    a = card["adapter"]
    state = stn["state"]
    if state not in STATE_FIPS:
        raise AdapterError(f"station state {state!r} unknown")
    sid = str(stn["Station_Id"]).zfill(6)
    t0, t1 = pd.Timestamp(start) - pd.Timedelta(days=1), pd.Timestamp(end) + pd.Timedelta(days=1)
    frames = []
    for year in range(t0.year, t1.year + 1):
        ds = (a.get("datasets") or {}).get(year) or (a.get("datasets") or {}).get(str(year))
        if not ds:
            continue
        m0 = t0.month if year == t0.year else 1
        m1 = t1.month if year == t1.year else 12
        months = ",".join(f"'{m}'" for m in range(m0, m1 + 1))          # month is a text column
        where = f"state_cd='{STATE_FIPS[state]}' AND station_id='{sid}' AND month in ({months})"
        url = f"https://{a['domain']}/resource/{ds}.csv"
        off = 0
        while True:
            params = {"$select": "month,day,hours,direction,lane,veh_count", "$where": where,
                      "$order": "month,day,hours,direction,lane", "$limit": 50000, "$offset": off}
            key = {"url": url, "params": params}
            txt = cache.cached_tool("socrata", key, lambda: http_get(url, params=params).decode()) if cache else \
                http_get(url, params=params).decode()
            part = pd.read_csv(io.StringIO(txt), dtype=str)
            if part.empty:
                break
            part["year"] = year
            frames.append(part)
            if len(part) < 50000:
                break
            off += 50000
    if not frames:
        raise AdapterError(f"no TMAS rows for station {sid} ({state}) in {start}..{end}")
    df = pd.concat(frames)
    df["month"], df["day"] = df["month"].astype(int), df["day"].astype(int)
    local = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"])) + \
        pd.to_timedelta(df["hours"].str.slice(0, 2).astype(int), unit="h") + HOUR      # end of the local hour
    utc = local.dt.tz_localize(STATE_TZ.get(state, _E), ambiguous="NaT", nonexistent="NaT").dt.tz_convert(None)
    vol = pd.to_numeric(df["veh_count"], errors="coerce")
    s = pd.Series(vol.values, index=utc.values).dropna()
    s = s[~s.index.isna()].groupby(level=0).sum()               # all directions and lanes
    full = pd.date_range(s.index.min().floor("D"), s.index.max().ceil("D"), freq="h")
    out = pd.DataFrame({card["variables"][0]["name"]: s.reindex(full)})
    out.attrs["station"] = {"id": sid, "state": state, "km": round(km, 1)}
    return _to_steps(out, int(card.get("step_hours", 1)), {})


def fetch(card: dict, anchor: dict | None, start: str, end: str, cache=None) -> pd.DataFrame:
    """Raw values (before transforms) between start and end (inclusive), indexed by day."""
    kind = card["adapter"]["type"]
    if kind == "csv":
        df = _csv(card, anchor, cache)
    elif kind == "socrata":
        df = _socrata(card, anchor, start, end, cache)
    elif kind == "json_rest":
        df = _json_rest(card, anchor, start, end, cache)
    elif kind == "gee":
        df = _gee(card, anchor, start, end, cache)
    elif kind == "tmas":
        df = _tmas(card, anchor, start, end, cache)
    else:
        raise AdapterError(f"unknown adapter type {kind!r}")
    if card.get("step_hours"):                              # sub-daily: keep the time; [start 00:00, end + 1 day]
        df.index = pd.to_datetime(df.index)
        df = df[~df.index.isna()]
        return df.loc[(df.index > pd.Timestamp(start)) & (df.index <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.isna()]
    return df.loc[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


def transform(df: pd.DataFrame, card: dict) -> pd.DataFrame:
    """Per-variable transform, computed on the full fetched series (only past values enter each step)."""
    out = {}
    for v in card["variables"]:
        s = df[v["name"]].astype(float)
        t = v.get("transform", "level")
        if t == "diff":
            s = s.diff()
        elif t == "log_return":
            s = np.log(s.where(s > 0)).diff()
        elif t == "log1p":
            s = np.log1p(s.clip(lower=0))
        elif t == "log1p_diff":
            s = np.log1p(s.diff().clip(lower=0))
        out[v["name"]] = s
    return pd.DataFrame(out, index=df.index)
