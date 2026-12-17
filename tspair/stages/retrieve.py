"""Stage 4: fetch the series of every primary anchor (and the series the gate controls need).

Per post: the primary resolved anchor is tried against the cards in the selection order; it gets the first card it
fits whose fetch succeeds (a county missing from a county source falls back to a state or country card). Each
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


def candidates(ctx, posts, dataset: str) -> dict:
    """post_id -> {"cards": [(card_id, anchor at the card's level), ...]} in selection order, or {"reason"}."""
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
        fits = [(c["id"], m) for c in cards if (m := at_scheme(prim, c["id_match"]["scheme"])) is not None]
        out[p.post_id] = {"cards": fits} if fits else {"reason": "no_card_for_anchor_level"}
    return out


def run(ctx, posts, dataset: str) -> dict:
    wcfg = load_config("window.yaml")
    w = wcfg[dataset]
    lock = R.frozen(dataset)
    cand = candidates(ctx, posts, dataset)
    dates = sorted(data.post_date(p) for p in posts)
    start = (date.fromisoformat(dates[0]) - timedelta(days=int(wcfg["history_factor"] * w["L"] * 1.5) + w["lag_days"] + 10)).isoformat()
    end = dates[-1]
    root = ctx.root / "series" / dataset
    index, counts = {}, {"fetched": 0, "failed": 0}

    def get(cid: str, key: str, anchor: dict) -> bool:
        """Fetch (card, key) once; True if a snapshot exists."""
        k = f"{cid}|{key}"
        if k in index:
            return index[k]["ok"]
        card = lock["cards"][cid]
        path = root / cid / f"{safe(key)}.csv"
        if not path.exists():
            try:
                df = fetch(card, anchor, start, end, ctx.cache)
                if df.dropna(how="all").empty:
                    raise ValueError("no values in the span")
            except (AdapterError, KeyError, ValueError) as exc:
                index[k] = {"ok": False, "error": str(exc)[:200]}
                counts["failed"] += 1
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index_label="date")
        index[k] = {"ok": True, "path": str(path.relative_to(ctx.root)), "card_version": card["version"]}
        counts["fetched"] += 1
        return True

    asg = {}
    for pid, c in cand.items():
        if "reason" in c:
            asg[pid] = c
            continue
        for cid, m in c["cards"]:
            if get(cid, m["id"], m):
                asg[pid] = {"card": cid, "key": m["id"], "anchor": m}
                break
        else:
            asg[pid] = {"reason": "fetch_failed"}
    for cid, c in lock["cards"].items():                 # global cards: used by the gate's fallback variant
        if c["id_match"]["scheme"] == "global":
            get(cid, "__global__", {"id": "__global__"})
    root.mkdir(parents=True, exist_ok=True)
    (root / "index.json").write_text(json.dumps({"start": start, "end": end, "assign": asg, "series": index}, indent=0))
    return counts


def load_series(ctx, dataset: str, card_id: str, key: str) -> pd.DataFrame | None:
    path = ctx.root / "series" / dataset / card_id / f"{safe(key)}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, index_col="date", parse_dates=["date"])
    return df
