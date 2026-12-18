"""Train and evaluate TEGA on the geoalign CSV (same split as roberta/: test = HOLDOUT crisis type).

    python -m tega.train --seed 42                      # cross-fit utility targets, then train and test TEGA
    python -m tega.train --seed 42 --target total       # gate on total gain Δ instead of Δ^ev
    python -m tega.train --seed 42 --oof outputs/tega/<name>/oof_seed42.npz   # reuse targets, skip cross-fitting

Step 1, cross-fitting (tega_math.md §6): the training events are split into --folds groups. For each group, a
base model (p0 + p1 heads, no gate) is trained on the other groups and scores the held-out group:
    Δ      = ℓ(p0) − ℓ(p1)                     total gain of the series
    Δ^ev   = mean_s ℓ(p1 | same-event window s) − ℓ(p1)   gain beyond knowing the event (stage4 "Evidence or Event?")
Step 2: TEGA is trained on all training events with
    L = CE(p) + λ0 CE(p0) + λ1 CE(p1) + λu Huber(Δ̂, Δ^oof) + λint L_interv
L_interv: with a window from another event, push Δ̂ down and keep p close to p0.
Step 3: η is set on dev per task (hard gate, best dev macro-F1; for urgent also the harm-bounded η, β = --harm_budget).
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from roberta.data import CSV_PATH, HOLDOUT, LABELS

from .data import MAIN_TASKS, Q_COLS, event_folds, load, swap_pool
from .model import TEGA

OUT_DIR = "outputs/tega"
MAX_LEN = 128
BATCH_SIZE = 16
LR_ENCODER = 2e-5
LR_HEAD = 1e-3
INTERVALS = (1, 2, 4, 8, 20)        # 6h, 12h, 24h, 48h, 5 days of 6-hourly steps
LOSS_CLIP = float(np.log(1e4))      # per-sample log loss clipped (tega_math.md §9)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_f1(task, y, pred):
    return float(f1_score(y, pred, labels=list(range(len(LABELS[task]))), average="macro", zero_division=0))


class Batches:
    """Tokenised once; a batch is a list of row indices. `win_rows` maps a row to the row whose window it gets."""

    def __init__(self, d, tok):
        self.d = d
        self.ids = tok(d["text"], truncation=True, max_length=MAX_LEN)["input_ids"]
        self.pad = tok.pad_token_id
        self.win = torch.tensor(d["window"])
        self.q = torch.tensor(d["q"])

    def loader(self, rows, shuffle, win_rows=None):
        rows = list(map(int, rows))
        return DataLoader(rows, batch_size=BATCH_SIZE, shuffle=shuffle,
                          collate_fn=lambda ks: self.collate(ks, win_rows))

    def collate(self, ks, win_rows=None):
        n = max(len(self.ids[k]) for k in ks)
        ids = torch.full((len(ks), n), self.pad)
        mask = torch.zeros((len(ks), n), dtype=torch.long)
        for r, k in enumerate(ks):
            ids[r, : len(self.ids[k])] = torch.tensor(self.ids[k])
            mask[r, : len(self.ids[k])] = 1
        wk = [win_rows[k] for k in ks] if win_rows is not None else ks
        return torch.tensor(ks), ids, mask, self.win[wk], self.q[ks]


def nll(lp, y):
    return (-lp.gather(1, y[:, None]).squeeze(1)).clamp(max=LOSS_CLIP)


def huber(u, kappa):
    a = u.abs()
    return torch.where(a <= kappa, 0.5 * u ** 2, kappa * (a - 0.5 * kappa))


def make_model(args, d, tasks, use_gate):
    L, C = d["window"].shape[1:]
    return TEGA(args.encoder, {t: len(LABELS[t]) for t in tasks}, L, C, INTERVALS, len(Q_COLS), use_gate)


@torch.no_grad()
def predict(model, B, rows, tasks, device, amp, win_rows=None):
    model.eval()
    out = {t: {k: [] for k in ("lp0", "lp1", "lp", "d_hat", "g")} for t in tasks}
    out["nu_bar"], out["rows"] = [], []
    for ks, ids, mask, win, q in B.loader(rows, False, win_rows):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            o, _ = model(ids.to(device), mask.to(device), win.to(device), q.to(device))
        out["rows"] += ks.tolist()
        out["nu_bar"] += o["nu_bar"].float().cpu().tolist()
        for t in tasks:
            for k in out[t]:
                if k in o[t]:
                    out[t][k].append(o[t][k].float().cpu())
    for t in tasks:
        out[t] = {k: torch.cat(v).numpy() for k, v in out[t].items() if v}
    out["rows"], out["nu_bar"] = np.array(out["rows"]), np.array(out["nu_bar"])
    return out


def dev_score(model, B, rows, tasks, device, amp):
    p = predict(model, B, rows, tasks, device, amp)
    head = "lp" if model.use_gate else "lp1"
    return float(np.mean([macro_f1(t, B.d["labels"][t][p["rows"]], p[t][head].argmax(-1)) for t in tasks]))


def fit(model, B, train_rows, dev_rows, tasks, args, device, oof=None, other_event=None):
    """Base model (no gate): CE(p0) + CE(p1). TEGA: eq. 17. Early stop on dev macro-F1."""
    amp = device.type == "cuda"
    model.to(device)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": LR_ENCODER}, {"params": rest, "lr": LR_HEAD}])
    labels = {t: torch.tensor(B.d["labels"][t]) for t in tasks}
    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, step = 0.0, 0
        for step, (ks, ids, mask, win, q) in enumerate(B.loader(train_rows, True), 1):
            ids, mask, win, q = ids.to(device), mask.to(device), win.to(device), q.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                o, (H, h_cls) = model(ids, mask, win, q)
                o_swap = None
                if model.use_gate and args.lambda_int > 0:
                    swap = torch.tensor([int(np.random.choice(other_event[int(k)])) for k in ks])
                    o_swap = model.heads(H, h_cls, mask, B.win[swap].to(device), q)
            loss = 0.0
            for t in tasks:
                y = labels[t][ks].to(device)
                ot = o[t]
                if not model.use_gate:
                    loss = loss + nll(ot["lp0"], y).mean() + nll(ot["lp1"], y).mean()
                    continue
                loss = loss + nll(ot["lp"], y).mean() + args.lambda0 * nll(ot["lp0"], y).mean() \
                    + args.lambda1 * nll(ot["lp1"], y).mean()
                target = torch.tensor(oof[t][ks.numpy()], device=device, dtype=torch.float32)
                ok = ~torch.isnan(target)
                if ok.any():
                    loss = loss + args.lambda_u * huber(ot["d_hat"][ok] - target[ok], args.kappa).mean()
                if o_swap is not None:
                    os_ = o_swap[t]
                    kl = (ot["lp0"].detach().exp() * (ot["lp0"].detach() - os_["lp"])).sum(-1)
                    loss = loss + args.lambda_int * (F.relu(os_["d_hat"]).mean() + kl.mean())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            if args.max_steps and step >= args.max_steps:
                break
        score = dev_score(model, B, dev_rows, tasks, device, amp)
        print(f"  epoch {epoch} loss {total / max(step, 1):.4f} dev F1 {score:.4f}", flush=True)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    return best


def crossfit(args, d, B, tasks, device):
    """Out-of-fold Δ and Δ^ev for every training row (NaN where a row has no same-event swap)."""
    amp = device.type == "cuda"
    n = len(d["text"])
    train_rows = np.where(d["part"] == "train")[0]
    dev_rows = np.where(d["part"] == "dev")[0]
    folds = event_folds(d, train_rows, args.folds, args.seed)
    delta = {t: np.full(n, np.nan, np.float32) for t in tasks}
    delta_ev = {t: np.full(n, np.nan, np.float32) for t in tasks}
    rng = np.random.default_rng(args.seed)
    for f, events in enumerate(folds):
        held = train_rows[np.isin(d["event"][train_rows], events)]
        fit_rows = train_rows[~np.isin(d["event"][train_rows], events)]
        stop_rows = dev_rows[~np.isin(d["event"][dev_rows], events)]
        print(f"fold {f + 1}/{len(folds)}: held-out events {events} ({len(held)} rows)", flush=True)
        set_seed(args.seed + f)
        model = make_model(args, d, tasks, use_gate=False)
        fit(model, B, fit_rows, stop_rows, tasks, args, device)
        p = predict(model, B, held, tasks, device, amp)
        rows = p["rows"]
        for t in tasks:
            y = d["labels"][t][rows]
            l0 = np.minimum(-p[t]["lp0"][np.arange(len(y)), y], LOSS_CLIP)
            l1 = np.minimum(-p[t]["lp1"][np.arange(len(y)), y], LOSS_CLIP)
            delta[t][rows] = l0 - l1
        pool = swap_pool(d, held)
        has = np.array([len(pool[int(r)]) > 0 for r in rows])
        l1_swap = {t: np.zeros(len(rows)) for t in tasks}
        for _ in range(args.swaps):
            win_rows = {int(r): int(rng.choice(pool[int(r)])) if len(pool[int(r)]) else int(r) for r in held}
            ps = predict(model, B, held, tasks, device, amp, win_rows)
            assert (ps["rows"] == rows).all()
            for t in tasks:
                y = d["labels"][t][rows]
                l1_swap[t] += np.minimum(-ps[t]["lp1"][np.arange(len(y)), y], LOSS_CLIP) / args.swaps
        for t in tasks:
            y = d["labels"][t][rows]
            l1 = np.minimum(-p[t]["lp1"][np.arange(len(y)), y], LOSS_CLIP)
            delta_ev[t][rows] = np.where(has, l1_swap[t] - l1, np.nan)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return delta, delta_ev, folds


def help_harm(y, pred0, pred, urgent=None):
    r = {"help": float(np.mean((pred0 != y) & (pred == y))), "harm": float(np.mean((pred0 == y) & (pred != y)))}
    if urgent is not None and (y == urgent).any():
        u = y == urgent
        r["harm_urgent"] = float(np.mean((pred0[u] == urgent) & (pred[u] != urgent)))
    return r


def evaluate(model, B, d, tasks, args, device):
    amp = device.type == "cuda"
    dev_rows = np.where(d["part"] == "dev")[0]
    test_rows = np.where(d["part"] == "test")[0]
    pd_, pt = predict(model, B, dev_rows, tasks, device, amp), predict(model, B, test_rows, tasks, device, amp)
    # robustness: every test post gets a window from another event (Idea 2 cross-event swap)
    rng = np.random.default_rng(args.seed)
    other = {int(r): int(rng.choice(np.where(d["event"] != d["event"][r])[0])) for r in test_rows}
    ps = predict(model, B, test_rows, tasks, device, amp, other)
    res = {}
    for t in tasks:
        yd, yt = d["labels"][t][pd_["rows"]], d["labels"][t][pt["rows"]]
        urgent = LABELS[t].index("urgent") if "urgent" in LABELS[t] else None
        dd, tt = pd_[t], pt[t]
        etas = np.unique(np.quantile(dd["d_hat"], np.linspace(0, 1, 41)))
        etas = np.concatenate([[-np.inf], etas, [np.inf]])

        def hard(p, eta):
            return np.where(p["d_hat"] > eta, p["lp1"].argmax(-1), p["lp0"].argmax(-1))

        eta_f1 = max(etas, key=lambda e: macro_f1(t, yd, hard(dd, e)))
        r = {"eta_f1": float(eta_f1)}
        if urgent is not None:
            ok = [e for e in etas if help_harm(yd, dd["lp0"].argmax(-1), hard(dd, e), urgent)
                  .get("harm_urgent", 0) <= args.harm_budget]
            r["eta_harm"] = float(min(ok))
        pred0, pred1, pred = tt["lp0"].argmax(-1), tt["lp1"].argmax(-1), tt["lp"].argmax(-1)
        l0 = -tt["lp0"][np.arange(len(yt)), yt]
        l1 = -tt["lp1"][np.arange(len(yt)), yt]
        oracle = np.where(l1 < l0, pred1, pred0)
        r["test_f1"] = {"p0_text": macro_f1(t, yt, pred0), "p1_grounded": macro_f1(t, yt, pred1),
                        "tega_soft": macro_f1(t, yt, pred), "tega_hard": macro_f1(t, yt, hard(tt, eta_f1)),
                        "oracle_gate": macro_f1(t, yt, oracle),
                        "tega_soft_swapped_window": macro_f1(t, yt, ps[t]["lp"].argmax(-1)),
                        "p1_swapped_window": macro_f1(t, yt, ps[t]["lp1"].argmax(-1))}
        if "eta_harm" in r:
            r["test_f1"]["tega_hard_harm_bounded"] = macro_f1(t, yt, hard(tt, r["eta_harm"]))
        r["help_harm_vs_p0"] = {"tega_soft": help_harm(yt, pred0, pred, urgent),
                                "p1_grounded": help_harm(yt, pred0, pred1, urgent)}
        delta_test = np.minimum(l0, LOSS_CLIP) - np.minimum(l1, LOSS_CLIP)
        r["gate"] = {"mean_g": float(tt["g"].mean()), "share_g_gt_0.5": float((tt["g"] > 0.5).mean()),
                     "mean_g_swapped_window": float(ps[t]["g"].mean()),
                     "corr_dhat_delta_test": float(np.corrcoef(tt["d_hat"], delta_test)[0, 1])
                     if delta_test.std() > 0 and tt["d_hat"].std() > 0 else None}
        res[t] = r
    res["null_mass"] = {"test": float(pt["nu_bar"].mean()), "test_swapped_window": float(ps["nu_bar"].mean())}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=MAIN_TASKS, choices=MAIN_TASKS)
    p.add_argument("--target", choices=["ev", "total"], default="ev", help="utility target for the gate")
    p.add_argument("--encoder", default="roberta-large")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--swaps", type=int, default=5, help="same-event swaps per row for Δ^ev")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lambda0", type=float, default=0.5)
    p.add_argument("--lambda1", type=float, default=0.5)
    p.add_argument("--lambda_u", type=float, default=1.0)
    p.add_argument("--lambda_int", type=float, default=0.1)
    p.add_argument("--kappa", type=float, default=1.0, help="Huber threshold")
    p.add_argument("--harm_budget", type=float, default=0.05, help="β: max dev HarmRate on urgent posts")
    p.add_argument("--oof", default=None, help="reuse saved cross-fitted targets (.npz)")
    p.add_argument("--max_steps", type=int, default=0, help="cap steps per epoch (smoke test)")
    p.add_argument("--limit", type=int, default=0, help="use only N rows per part (smoke test)")
    p.add_argument("--csv", default=CSV_PATH, help="dataset CSV (tab-separated, export_csv.py format)")
    p.add_argument("--holdout_event", default=None, help="test on this one event (default: HOLDOUT crisis type)")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load(args.csv, args.holdout_event)
    if args.limit:
        rng = np.random.default_rng(args.seed)          # random rows, so several events stay in
        keep = np.sort(np.concatenate([rng.permutation(np.where(d["part"] == s)[0])[: args.limit]
                                       for s in ("train", "dev", "test")]))
        d = {k: ([v[i] for i in keep] if isinstance(v, list) else
                 {t: a[keep] for t, a in v.items()} if isinstance(v, dict) else v[keep]) for k, v in d.items()}
    tasks = args.tasks
    name = args.name or f"tega_{args.target}_{'-'.join(tasks)}" + (f"_out-{args.holdout_event}" if args.holdout_event else "")
    out = os.path.join(OUT_DIR, name)
    os.makedirs(out, exist_ok=True)
    B = Batches(d, AutoTokenizer.from_pretrained(args.encoder))

    if args.oof:
        z = np.load(args.oof, allow_pickle=True)
        delta = {t: z[f"delta_{t}"] for t in tasks}
        delta_ev = {t: z[f"delta_ev_{t}"] for t in tasks}
        folds = z["folds"].tolist()
    else:
        delta, delta_ev, folds = crossfit(args, d, B, tasks, device)
        np.savez(os.path.join(out, f"oof_seed{args.seed}.npz"), folds=np.array(folds, dtype=object),
                 tweet_id=d["tweet_id"], **{f"delta_{t}": delta[t] for t in tasks},
                 **{f"delta_ev_{t}": delta_ev[t] for t in tasks})
    target = delta_ev if args.target == "ev" else delta

    train_rows = np.where(d["part"] == "train")[0]
    dev_rows = np.where(d["part"] == "dev")[0]
    other_event = {int(r): train_rows[d["event"][train_rows] != d["event"][r]] for r in train_rows}
    print("final TEGA model", flush=True)
    set_seed(args.seed)
    model = make_model(args, d, tasks, use_gate=True)
    best = fit(model, B, train_rows, dev_rows, tasks, args, device, oof=target, other_event=other_event)
    res = evaluate(model, B, d, tasks, args, device)

    oof_stats = {t: {"delta_mean": float(np.nanmean(delta[t])), "delta_ev_mean": float(np.nanmean(delta_ev[t])),
                     "share_delta_ev_gt_0": float(np.nanmean(delta_ev[t] > 0)),
                     "rows_without_swap": int(np.isnan(delta_ev[t][train_rows]).sum())} for t in tasks}
    result = {"args": vars(args), "holdout": args.holdout_event or HOLDOUT, "folds": folds, "dev_best": best, "oof": oof_stats,
              "sizes": {s: int((d["part"] == s).sum()) for s in ("train", "dev", "test")}, **res}
    path = os.path.join(out, f"seed{args.seed}.json")
    json.dump(result, open(path, "w"), indent=1, default=str)
    for t in tasks:
        print(t, json.dumps(res[t]["test_f1"]))
    print("wrote", path)


if __name__ == "__main__":
    main()
