"""Stage 4: fetch the series of every primary anchor (and the series the gate controls need).

Per post: the primary resolved anchor is tried against the cards in the selection order; it gets the first card it
fits whose fetch succeeds (a county missing from a county source falls back to a state or country card). Each
(card, key) is fetched over the days its posts need, with extra history for the time-shift control:
for each post [date - (history_factor * L steps + lag + 2 days), date], overlapping spans merged. A card is not
used for a post dated outside the card's ``coverage`` (reason ``outside_coverage`` when no card is left). Raw values are saved as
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
        fits = [(c["id"], m) for c in cards
                if (m := at_scheme(prim, c["id_match"]["scheme"], c["id_match"])) is not None]
        if not fits:
            out[p.post_id] = {"reason": "no_point" if any(c["id_match"]["scheme"] == "point" for c in cards)
                              else "no_card_for_anchor_level"}
            continue
        d = data.post_date(p)
        inside = [(cid, m) for cid, m in fits if in_coverage(lock["cards"][cid], d)]
        out[p.post_id] = {"cards": inside} if inside else {"reason": "outside_coverage"}
    return out


def in_coverage(card: dict, d: str) -> bool:
    cov = card.get("coverage") or {}
    return str(cov.get("start") or "0000") <= d <= str(cov.get("end") or "9999")


def history_days(w: dict, wcfg: dict) -> int:
    steps = wcfg["history_factor"] * w["L"]
    hours = w.get("step_hours", 24) * steps * (1.5 if w.get("calendar") == "series" else 1)
    return int(hours / 24) + int(w.get("lag_days", 0)) + int(w.get("lag_hours", 0) / 24) + 2


def spans(dates: list[str], back: int) -> list[tuple[str, str]]:
    """Merged [d - back, d] day spans."""
    iv = sorted((date.fromisoformat(d) - timedelta(days=back), date.fromisoformat(d)) for d in set(dates))
    out = []
    for a, b in iv:
        if out and a <= out[-1][1] + timedelta(days=1):
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return [(a.isoformat(), b.isoformat()) for a, b in out]


def run(ctx, posts, dataset: str) -> dict:
    wcfg = load_config("window.yaml")
    w = wcfg[dataset]
    lock = R.frozen(dataset)
    cand = candidates(ctx, posts, dataset)
    pdate = {p.post_id: data.post_date(p) for p in posts}
    dates = sorted(pdate.values())
    back = history_days(w, wcfg)
    need = {}                                             # (card, key) -> post dates that may use it
    for pid, c in cand.items():
        for cid, m in c.get("cards", []):
            need.setdefault(f"{cid}|{m['id']}", []).append(pdate[pid])
    start = (date.fromisoformat(dates[0]) - timedelta(days=back)).isoformat()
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
        meta = {}
        if not path.exists():
            try:
                parts = []
                for a0, a1 in (spans(need[k], back) if k in need else [(start, end)]):
                    part = fetch(card, anchor, a0, a1, ctx.cache)
                    meta.update(part.attrs)
                    parts.append(part)
                df = pd.concat(parts)
                df = df[~df.index.duplicated()].sort_index()
                if df.dropna(how="all").empty:
                    raise ValueError("no values in the span")
            except (AdapterError, KeyError, ValueError, OSError) as exc:
                index[k] = {"ok": False, "error": str(exc)[:200]}
                counts["failed"] += 1
                return False
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index_label="date")
        index[k] = {"ok": True, "path": str(path.relative_to(ctx.root)), "card_version": card["version"], **meta}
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
            errs = [index.get(f"{cid}|{m['id']}", {}).get("error", "") for cid, m in c["cards"]]
            asg[pid] = {"reason": "no_station_within_radius" if any("no_station_within_radius" in e for e in errs)
                        else "fetch_failed"}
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
    return pd.read_csv(path, index_col="date", parse_dates=["date"])
