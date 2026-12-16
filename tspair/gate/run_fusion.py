"""L2 probe: RoBERTa-large early fusion (geoalign/roberta/model.py), arms T, T+S, T+S_perm, T+M.

Window input: per-variable z-score with train statistics, missing -> 0, plus the mask as extra channels.
Training as geoalign/roberta/train.py: max length 128, batch 16, 10 epochs, early stop on validation
macro-F1 (patience 3), Adam 2e-5 encoder / 1e-3 head, focal loss gamma 2.
"""

from __future__ import annotations

import random

import numpy as np

from .stats import macro_f1

MAX_LEN, BATCH, EPOCHS, PATIENCE, LR_ENC, LR_HEAD, GAMMA = 128, 16, 10, 3, 2e-5, 1e-3, 2.0


def prep_window(W: np.ndarray, split: np.ndarray) -> np.ndarray:
    tr = split == "train"
    mu = np.nanmean(W[tr], axis=(0, 1))
    sd = np.nanstd(W[tr], axis=(0, 1))
    sd = np.where(sd > 0, sd, 1.0)
    Z = (W - mu) / sd
    mask = (~np.isnan(W)).astype(np.float32)
    return np.concatenate([np.nan_to_num(Z), mask], axis=2).astype(np.float32)


def train_eval(texts, y, split, window, seed: int, n_classes: int) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer

    try:                                        # run from the repo root: roberta is a top-level package
        from roberta.model import ENCODER, FocalLoss, RobertaClassifier
    except ImportError:
        from geoalign.roberta.model import ENCODER, FocalLoss, RobertaClassifier

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    tok = AutoTokenizer.from_pretrained(ENCODER)
    use_ts = window is not None
    win = window if use_ts else np.zeros((len(texts), 1, 1), np.float32)
    ids = tok(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]

    def batches(idx, shuffle):
        idx = np.array(idx)
        if shuffle:
            idx = idx[np.random.permutation(len(idx))]
        for i in range(0, len(idx), BATCH):
            b = idx[i:i + BATCH]
            n = max(len(ids[k]) for k in b)
            I = torch.full((len(b), n), tok.pad_token_id)
            M = torch.zeros((len(b), n), dtype=torch.long)
            for r, k in enumerate(b):
                I[r, :len(ids[k])] = torch.tensor(ids[k]); M[r, :len(ids[k])] = 1
            yield I.to(dev), M.to(dev), torch.tensor(win[b]).to(dev), torch.tensor(y[b]).to(dev)

    model = RobertaClassifier({"y": n_classes}, use_ts=use_ts, ts_shape=win.shape[1:]).to(dev)
    head = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.Adam([{"params": model.encoder.parameters(), "lr": LR_ENC}, {"params": head, "lr": LR_HEAD}])
    loss_fn = FocalLoss(GAMMA)

    def predict(idx):
        model.eval()
        out = []
        with torch.no_grad():
            for I, M, Wb, _ in batches(idx, False):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    out.append(model(I, M, Wb)["y"].float().argmax(-1).cpu().numpy())
        return np.concatenate(out)

    tr, va, te = [np.where(split == s)[0] for s in ("train", "val", "test")]
    best, state, bad = -1.0, None, 0
    for _ in range(EPOCHS):
        model.train()
        for I, M, Wb, yb in batches(tr, True):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(I, M, Wb)["y"]
            loss = loss_fn(logits.float(), yb)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        f = macro_f1(y[va], predict(va))
        if f > best:
            best, bad = f, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return predict(te)
