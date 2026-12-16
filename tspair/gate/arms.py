"""Gate inputs per post: the true window S and the controls.

- S_perm:   windows shuffled across posts of the same split (keeps the distribution, breaks the pairing).
- S_time:   same anchor, window moved back by U(a, b) x L calendar steps, so it lies wholly before the true
            window (never in the future of the post).
- S_anchor: same cutoff, another anchor of the same card with an observed window at that cutoff.
- M:        anchor id one-hot (top K) + day of week + day index; no series values.
A control that cannot be built for a post (no history, no other anchor) is NaN; that post is then left out
of that comparison only.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..stages.align import SeriesBank, window_at


def stack_true(pairs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    V = np.array([[[np.nan if x is None else x for x in row] for row in p["values"]] for p in pairs], dtype=float)
    return V, ~np.isnan(V)


def perm(V: np.ndarray, splits: np.ndarray, rng) -> np.ndarray:
    out = V.copy()
    for s in np.unique(splits):
        idx = np.where(splits == s)[0]
        out[idx] = V[rng.permutation(idx)]
    return out


def time_shift(pairs, bank: SeriesBank, L: int, calendar: str, lo_hi, rng, min_obs: float) -> np.ndarray:
    out = np.full((len(pairs), L, len(pairs[0]["variables"])), np.nan)
    for i, p in enumerate(pairs):
        ts = bank.get(p["card"], p["id"])
        c = pd.Timestamp(p["cutoff"])
        k = int(round(rng.uniform(*lo_hi) * L))
        if calendar == "daily":
            c2 = c - pd.Timedelta(days=k)
        else:
            cal = ts.index[ts.index <= c]
            if len(cal) <= k:
                continue
            c2 = cal[-1 - k]
        _, vals, mask = window_at(ts, c2, L, calendar)
        if mask.mean() >= min_obs:
            out[i] = vals
    return out


def anchor_swap(pairs, bank: SeriesBank, L: int, calendar: str, rng, min_obs: float) -> np.ndarray:
    out = np.full((len(pairs), L, len(pairs[0]["variables"])), np.nan)
    keys = {}
    for p in pairs:
        keys.setdefault(p["card"], set()).add(p["id"])
    for i, p in enumerate(pairs):
        others = sorted(keys[p["card"]] - {p["id"]})
        rng.shuffle(others)
        for k in others[:20]:
            ts = bank.get(p["card"], k)
            if ts is None:
                continue
            _, vals, mask = window_at(ts, pd.Timestamp(p["cutoff"]), L, calendar)
            if mask.mean() >= min_obs:
                out[i] = vals
                break
    return out


def meta(pairs, post_dates: list[str], top_k: int, start: str) -> np.ndarray:
    ids = pd.Series([p["id"] for p in pairs])
    top = list(ids.value_counts().index[:top_k])
    oh = np.zeros((len(pairs), len(top) + 1))
    for i, a in enumerate(ids):
        oh[i, top.index(a) if a in top else len(top)] = 1
    d = pd.to_datetime(post_dates)
    dow = np.eye(7)[d.dayofweek]
    day = ((d - pd.Timestamp(start)).days.to_numpy() / 365.0)[:, None]
    return np.hstack([oh, dow, day])
