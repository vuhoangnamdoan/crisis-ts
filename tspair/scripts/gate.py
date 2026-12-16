"""Series-helps gate on the paired subset of one dataset (RESEARCH_CONTEXT.md 4.4).

    python -m tspair.scripts.gate --run pilot --dataset wnut2020 --level 1
    python -m tspair.scripts.gate --run pilot --dataset wnut2020 --level 2
    python -m tspair.scripts.gate --run pilot --dataset wnut2020 --level 1 --fallback-card <global card id>

Rule: Delta_X = mean_r [F1(T+S) - F1(T+X_r)]; the series helps if Delta for X = T, S_perm and M are all > 0
with a 95% paired-bootstrap interval above 0. Writes tspair/outputs/gate_<dataset>[_fallback]_L<level>.{md,json}.
--fallback-card: posts with no usable anchor get the series of this global card (variant, reported apart).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .. import data
from ..gate import arms as G
from ..gate.features import series_summary, text_embeddings
from ..gate.probe_lr import fit_predict
from ..gate.stats import macro_f1, paired_delta
from ..pipeline import Ctx
from ..stages import unique
from ..stages.align import SeriesBank, cutoff_of, window_at
from ..store import OUTPUTS_DIR, load_config

RULE = ["T", "S_perm", "M"]


def build_pairs(ctx, posts, dataset, fallback_card, bank, w):
    al = ctx.store("align").read_map(dataset)
    rows = []
    for p in posts:
        r = al.get(p.post_id)
        if r and r["paired"]:
            rows.append((p, r))
        elif fallback_card and r and r["reason"] == "no_primary_anchor":
            ts = bank.get(fallback_card, "__global__")
            c = cutoff_of(data.post_date(p), w["lag_days"])
            steps, vals, mask = window_at(ts, c, w["L"], w["calendar"])
            if mask.mean() >= load_config("window.yaml").get("min_observed", 0.5):
                rows.append((p, {"post_id": p.post_id, "paired": True, "card": fallback_card, "id": "__global__",
                                 "variables": list(ts.columns), "cutoff": str(c.date()),
                                 "values": [[None if np.isnan(x) else float(x) for x in row] for row in vals]}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--level", type=int, choices=[1, 2], default=1)
    ap.add_argument("--fallback-card", default=None)
    a = ap.parse_args()

    g = load_config("gate.yaml")
    w = load_config("window.yaml")[a.dataset]
    min_obs = load_config("window.yaml").get("min_observed", 0.5)
    labels = load_config("datasets.yaml")[a.dataset]["labels"]
    ctx = Ctx(a.run)
    posts = unique(data.load(a.dataset))          # first occurrence of repeated IDs only
    bank = SeriesBank(ctx, a.dataset)
    rows = build_pairs(ctx, posts, a.dataset, a.fallback_card, bank, w)
    if not rows:
        raise SystemExit("no paired posts")
    P = [p for p, _ in rows]
    R = [r for _, r in rows]
    y = np.array([labels.index(p.label) for p in P])
    split = np.array([p.split for p in P])
    te = split == "test"
    S, _ = G.stack_true(R)
    dates = [data.post_date(p) for p in P]
    M = G.meta(R, dates, g["meta_top_anchors"], min(dates))
    rng = np.random.default_rng(0)
    sizes = {s: int((split == s).sum()) for s in ("train", "val", "test")}
    print("paired posts per split:", sizes)

    tag = f"{a.dataset}{'_fallback' if a.fallback_card else ''}_L{a.level}"
    result = {"dataset": a.dataset, "level": a.level, "fallback_card": a.fallback_card, "sizes": sizes,
              "label_share_test": {labels[k]: float((y[te] == k).mean()) for k in range(len(labels))}}

    if a.level == 1:
        E = text_embeddings([p.text for p in P], g["encoder"], g["max_len"],
                            ctx.root / "gate" / f"emb_{tag}_{g['encoder'].replace('/', '_')}.npy")
        FS = series_summary(S)
        C = g["l1_C_grid"]
        pred = {"T": fit_predict(E, y, split, C), "S": fit_predict(FS, y, split, C),
                "TS": fit_predict(np.hstack([E, FS]), y, split, C), "TM": fit_predict(np.hstack([E, M]), y, split, C)}
        ctrl = {"S_perm": [], "S_time": [], "S_anchor": []}
        for r in range(g["l1_seeds"]):
            rg = np.random.default_rng(r)
            ctrl["S_perm"].append(fit_predict(np.hstack([E, series_summary(G.perm(S, split, rg))]), y, split, C, r))
            ctrl["S_time"].append(fit_predict(np.hstack([E, series_summary(
                G.time_shift(R, bank, w["L"], w["calendar"], g["time_shift_steps"], rg, min_obs))]), y, split, C, r))
            ctrl["S_anchor"].append(fit_predict(np.hstack([E, series_summary(
                G.anchor_swap(R, bank, w["L"], w["calendar"], rg, min_obs))]), y, split, C, r))
        yt = y[te]
        result["f1"] = {k: (None if v is None else macro_f1(yt, v)) for k, v in pred.items()}
        deltas = {"T": paired_delta(yt, pred["TS"], [pred["T"]], g["bootstrap"], g["alpha"]),
                  "M": paired_delta(yt, pred["TS"], [pred["TM"]], g["bootstrap"], g["alpha"])}
        for k, lst in ctrl.items():
            lst = [v for v in lst if v is not None]
            if not lst:
                deltas[k] = None
                continue
            ok = np.all([v >= 0 for v in lst], axis=0)          # test posts where every draw was built
            deltas[k] = paired_delta(yt[ok], pred["TS"][ok], [v[ok] for v in lst], g["bootstrap"], g["alpha"])
            result["f1"][f"T{k}"] = float(np.mean([macro_f1(yt[ok], v[ok]) for v in lst]))
    else:
        from ..gate.run_fusion import prep_window, train_eval
        texts = [p.text for p in P]
        Wtrue = prep_window(S, split)
        preds = {k: [] for k in g["l2_arms"]}
        for seed in g["l2_seeds"]:
            rg = np.random.default_rng(seed)
            inputs = {"T": None, "TS": Wtrue, "TS_perm": prep_window(G.perm(S, split, rg), split),
                      "TM": M[:, None, :].astype(np.float32)}
            for arm in g["l2_arms"]:
                print(f"seed {seed} arm {arm}", flush=True)
                preds[arm].append(train_eval(texts, y, split, inputs[arm], seed, len(labels)))
        yt = y[te]
        result["f1"] = {k: float(np.mean([macro_f1(yt, v) for v in lst])) for k, lst in preds.items()}
        result["f1_per_seed"] = {k: [macro_f1(yt, v) for v in lst] for k, lst in preds.items()}
        deltas = {"T": paired_delta(yt, preds["TS"], preds["T"], g["bootstrap"], g["alpha"]),
                  "S_perm": paired_delta(yt, preds["TS"], preds["TS_perm"], g["bootstrap"], g["alpha"]),
                  "M": paired_delta(yt, preds["TS"], preds["TM"], g["bootstrap"], g["alpha"])}
    result["deltas"] = deltas
    result["passes"] = all(deltas.get(k) and deltas[k]["passes"] for k in RULE)

    lines = [f"# Gate: {a.dataset}, level {a.level}" + (f", fallback card {a.fallback_card}" if a.fallback_card else ""),
             "", f"Paired posts: {sizes}", f"Test label share: {result['label_share_test']}", "",
             "| Arm | Test macro-F1 |", "|---|---|"]
    lines += [f"| {k} | {'n/a' if v is None else f'{v:.4f}'} |" for k, v in result["f1"].items()]
    lines += ["", "| Control X | Delta (T+S minus T+X) | 95% CI | n test | draws | passes |", "|---|---|---|---|---|---|"]
    for k, d in deltas.items():
        lines.append(f"| {k} | n/a | | | | |" if not d else
                     f"| {k} | {d['delta']:+.4f} | [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] | {d['n_test']} | "
                     f"{d['draws']} | {d['passes']} |")
    lines += ["", f"**Rule (T, S_perm, M all pass): {'PASS' if result['passes'] else 'FAIL'}**"]
    out = OUTPUTS_DIR / f"gate_{tag}"
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps(result, indent=1, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
