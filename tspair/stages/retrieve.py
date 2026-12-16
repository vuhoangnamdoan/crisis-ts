"""Stage 4: fetch the series of every primary anchor (and the series the gate controls need).

Per post: the primary resolved anchor is mapped to the first card in the selection order it fits. Each
(card, key) is fetched once over the whole span needed, with extra history for the time-shift control:
[first post date - (history_factor * L + lag + 10) days, last post date]. Raw values are saved as
``<run>/series/<dataset>/<card>/<key>.csv`` (snapshot) and listed in ``<run>/series/<dataset>/index.json``.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta

import pandas as pd

from .. import data
from ..discovery import registry as R
from ..discovery.adapters import AdapterError, fetch
from ..discovery.anchors_view import at_scheme
from ..store import load_config
from . import unique


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def assign(ctx, posts, dataset: str) -> dict:
    """post_id -> {card, key, anchor} or {reason}."""
    sel = json.loads((ctx.root / "select" / f"{dataset}.json").read_text())
    lock = R.frozen(dataset)
    cards = [lock["cards"][o["id"]] for o in sel["order"]]
    res = ctx.store("resolve").read_map(dataset)
    out = {}
    for p in unique(posts):
        r = res.get(p.post_id)
        if r is None or r["primary"] is None:
            out[p.post_id] = {"reason": "no_primary_anchor"}
            continue
        prim = r["resolved"][r["primary"]]
        for c in cards:
            m = at_scheme(prim, c["id_match"]["scheme"])
            if m is not None:
                out[p.post_id] = {"card": c["id"], "key": m["id"], "anchor": m}
                break
        else:
            out[p.post_id] = {"reason": "no_card_for_anchor_level"}
    return out


def run(ctx, posts, dataset: str) -> dict:
    wcfg = load_config("window.yaml")
    w = wcfg[dataset]
    lock = R.frozen(dataset)
    asg = assign(ctx, posts, dataset)
    dates = sorted(data.post_date(p) for p in posts)
    start = (date.fromisoformat(dates[0]) - timedelta(days=int(wcfg["history_factor"] * w["L"] * 1.5) + w["lag_days"] + 10)).isoformat()
    end = dates[-1]
    root = ctx.root / "series" / dataset
    index, counts = {}, {"fetched": 0, "failed": 0}
    pairs = {(a["card"], a["key"]): a["anchor"] for a in asg.values() if "card" in a}
    for cid, c in lock["cards"].items():                 # global cards: used by the gate's fallback variant
        if c["id_match"]["scheme"] == "global":
            pairs[(cid, "__global__")] = {"id": "__global__"}
    for (cid, key), anchor in sorted(pairs.items()):
        card = lock["cards"][cid]
        path = root / cid / f"{safe(key)}.csv"
        if not path.exists():
            try:
                df = fetch(card, anchor, start, end, ctx.cache)
            except (AdapterError, KeyError, ValueError) as exc:
                index[f"{cid}|{key}"] = {"ok": False, "error": str(exc)[:200]}
                counts["failed"] += 1
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index_label="date")
        index[f"{cid}|{key}"] = {"ok": True, "path": str(path.relative_to(ctx.root)), "card_version": card["version"]}
        counts["fetched"] += 1
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps({"start": start, "end": end, "assign": asg, "series": index}, indent=0))
    return counts


def load_series(ctx, dataset: str, card_id: str, key: str) -> pd.DataFrame | None:
    path = ctx.root / "series" / dataset / card_id / f"{safe(key)}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    return df
