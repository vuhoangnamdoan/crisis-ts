"""Load the geoalign CSV for TEGA: same split and window scaling as roberta/ (test = HOLDOUT crisis type),
plus event IDs, reliability features Q and same-event swap candidates."""

import numpy as np
import pandas as pd

from roberta.data import CSV_PATH, HOLDOUT, LABELS, parse_window

MAIN_TASKS = ["useful", "urgent", "humanitarian"]
# Reliability features Q (per post): how the site was found. Binary, from the CSV.
Q_COLS = [("level", "county"), ("tier", "B"), ("how", "picked"), ("group", "event")]   # group=event: Path 2 row


def load(path=CSV_PATH, holdout_event=None):
    """Test = one event if `holdout_event` is given, else the HOLDOUT crisis type (as roberta/)."""
    df = pd.read_csv(path, sep="\t").reset_index(drop=True)
    windows = np.stack([parse_window(w) for w in df.Window]).astype(np.float32)   # (n, L, C)
    if holdout_event:
        if holdout_event not in set(df.event):
            raise SystemExit(f"unknown event {holdout_event!r}; events: {sorted(set(df.event))}")
        test = (df.event == holdout_event).to_numpy()
    else:
        test = (df.Crisis_Type == HOLDOUT).to_numpy()
    part = np.where(test, "test", df.split.to_numpy())                          # train / dev / test

    train = part == "train"
    mean = np.nanmean(windows[train], (0, 1))
    std = np.nanstd(windows[train], (0, 1)) + 1e-6
    windows = (windows - mean) / std                                            # NaN stays NaN (masked later)

    q = np.stack([(df[c] == v).to_numpy() for c, v in Q_COLS], 1).astype(np.float32)
    labels = {t: df[f"label_{t}"].map({c: i for i, c in enumerate(names)}).to_numpy()
              for t, names in LABELS.items()}
    # a window is identified by its site and end time; same-event swaps must change it
    wkey = (df.site_id.astype(str) + "|" + df.window_end.astype(str)).to_numpy()
    return {"text": df.Text.tolist(), "window": windows, "q": q, "labels": labels,
            "event": df.event.to_numpy(), "type": df.Crisis_Type.to_numpy(), "part": part,
            "wkey": wkey, "tweet_id": df.tweet_id.to_numpy()}


def swap_pool(d, rows):
    """For each row in `rows`: rows of the same event (within `rows`) with a different window."""
    rows = np.asarray(rows)
    by_event = {}
    for r in rows:
        by_event.setdefault(d["event"][r], []).append(r)
    pool = {}
    for r in rows:
        cand = [s for s in by_event[d["event"][r]] if d["wkey"][s] != d["wkey"][r]]
        pool[int(r)] = np.array(cand, dtype=int)
    return pool


def event_folds(d, rows, n_folds, seed):
    """Split the events of `rows` into n_folds groups, balanced by crisis type and size."""
    rng = np.random.default_rng(seed)
    ev = pd.DataFrame({"event": d["event"][rows], "type": d["type"][rows]})
    sizes = ev.groupby(["type", "event"]).size().reset_index(name="n")
    sizes = sizes.sample(frac=1, random_state=int(rng.integers(1 << 31))).sort_values(["type", "n"], ascending=False)
    folds, load_ = [[] for _ in range(n_folds)], np.zeros(n_folds)
    for _, r in sizes.iterrows():                    # greedy: next event to the lightest fold
        f = int(np.argmin(load_))
        folds[f].append(r.event)
        load_[f] += r.n
    return folds
