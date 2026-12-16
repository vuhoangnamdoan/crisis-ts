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


def fetch(card: dict, anchor: dict | None, start: str, end: str, cache=None) -> pd.DataFrame:
    """Raw values (before transforms) between start and end (inclusive), indexed by day."""
    kind = card["adapter"]["type"]
    if kind == "csv":
        df = _csv(card, anchor, cache)
    elif kind == "socrata":
        df = _socrata(card, anchor, start, end, cache)
    elif kind == "json_rest":
        df = _json_rest(card, anchor, start, end, cache)
    else:
        raise AdapterError(f"unknown adapter type {kind!r}")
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
