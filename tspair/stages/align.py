"""Stage 5: leak-safe alignment.

W(t) = { s(t - lag) - k*step : k = L-1..0 }, s(x) = last step of the calendar at or before x.
Posting date D (UTC day; day-resolution posts have only D). Cutoff c = D - lag days, so every value in the
window is dated c or earlier. Calendar "series": the dates present in the fetched file (trading days);
"daily": every calendar day. Missing values are masked, never filled. A window with fewer than
``min_observed`` observed values is not paired (reason ``window_mostly_missing``).
"""

from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .. import data
from ..discovery import registry as R
from ..discovery.adapters import transform
from ..records import PairOutput
from ..store import load_config
from . import unique
from .retrieve import load_series


def cutoff_of(post_date: str, lag_days: int) -> pd.Timestamp:
    return pd.Timestamp(date.fromisoformat(post_date) - timedelta(days=lag_days))


def window_at(ts: pd.DataFrame, cutoff: pd.Timestamp, L: int, calendar: str):
    """(dates, values L x V, mask L x V) of the L steps ending at the last step <= cutoff."""
    if calendar == "daily":
        steps = pd.date_range(end=cutoff, periods=L, freq="D")
    else:
        cal = ts.index[ts.index <= cutoff]
        steps = cal[-L:]
        if len(steps) < L:                                   # pad the front with missing steps
            steps = pd.DatetimeIndex([pd.NaT] * (L - len(steps))).append(steps)
    vals = ts.reindex(steps).to_numpy(dtype=float) if len(ts.columns) else np.zeros((L, 0))
    mask = ~np.isnan(vals)
    return steps, vals, mask


class SeriesBank:
    """Transformed series per (card, key), loaded once."""

    def __init__(self, ctx, dataset: str):
        self.ctx, self.dataset = ctx, dataset
        self.lock = R.frozen(dataset)
        self._m = {}

    def get(self, card_id: str, key: str) -> pd.DataFrame | None:
        k = (card_id, key)
        if k not in self._m:
            raw = load_series(self.ctx, self.dataset, card_id, key)
            self._m[k] = None if raw is None else transform(raw, self.lock["cards"][card_id])
        return self._m[k]


def run(ctx, posts, dataset: str) -> dict:
    wcfg = load_config("window.yaml")
    w = wcfg[dataset]
    idx = json.loads((ctx.root / "series" / dataset / "index.json").read_text())
    bank = SeriesBank(ctx, dataset)
    store = ctx.store("align")
    counts = {"paired": 0}
    for p in store.pending(unique(posts)):
        a = idx["assign"].get(p.post_id, {"reason": "not_assigned"})
        if "card" not in a:
            store.append(dataset, [PairOutput(p.post_id, False, a["reason"])])
            counts[a["reason"]] = counts.get(a["reason"], 0) + 1
            continue
        ts = bank.get(a["card"], a["key"])
        if ts is None:
            store.append(dataset, [PairOutput(p.post_id, False, "fetch_failed", card=a["card"], id=a["key"])])
            counts["fetch_failed"] = counts.get("fetch_failed", 0) + 1
            continue
        c = cutoff_of(data.post_date(p), w["lag_days"])
        steps, vals, mask = window_at(ts, c, w["L"], w["calendar"])
        real = [d for d in steps if not pd.isna(d)]
        assert all(d <= c for d in real), f"leak: window step after cutoff for {p.post_id}"
        card = bank.lock["cards"][a["card"]]
        obs = mask.mean() if mask.size else 0.0
        ok = obs >= wcfg.get("min_observed", 0.5)
        rec = PairOutput(p.post_id, bool(ok), "" if ok else "window_mostly_missing", card=a["card"],
                         card_version=card["version"], id_scheme=card["id_match"]["scheme"], id=a["key"],
                         variables=[v["name"] for v in card["variables"]],
                         dates=[None if pd.isna(d) else str(d.date()) for d in steps],
                         values=[[None if np.isnan(x) else float(x) for x in row] for row in vals],
                         mask=mask.astype(int).tolist(), cutoff=str(c.date()))
        store.append(dataset, [rec])
        key = "paired" if ok else "window_mostly_missing"
        counts[key] = counts.get(key, 0) + 1
    return counts
