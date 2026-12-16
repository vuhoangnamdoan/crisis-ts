"""L1 features: frozen text embeddings and series summary features."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def series_summary(W: np.ndarray) -> np.ndarray:
    """W: N x L x V (NaN = missing). Per variable: last, mean, std, slope, last change, last z-score;
    plus the observed share. Missing summaries -> 0. Rows that are all NaN (control not built) stay NaN."""
    N, L, V = W.shape
    t = np.arange(L, dtype=float)
    feats = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for v in range(V):
            x = W[:, :, v]
            obs = ~np.isnan(x)
            mean = np.nanmean(np.where(obs, x, np.nan), axis=1)
            std = np.nanstd(x, axis=1)
            last = np.array([r[o][-1] if o.any() else np.nan for r, o in zip(x, obs)])
            prev = np.array([r[o][-2] if o.sum() > 1 else np.nan for r, o in zip(x, obs)])
            slope = np.array([np.polyfit(t[o], r[o], 1)[0] if o.sum() > 1 else np.nan for r, o in zip(x, obs)])
            z = (last - mean) / np.where(std > 0, std, np.nan)
            feats += [last, mean, std, slope, last - prev, z, obs.mean(axis=1)]
    F = np.stack(feats, axis=1)
    empty = np.isnan(W).all(axis=(1, 2))
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)
    F[empty] = np.nan
    return F


def text_embeddings(texts: list[str], encoder: str, max_len: int, cache_path: Path, batch: int = 32) -> np.ndarray:
    """Mean-pooled last hidden layer of a frozen encoder, cached as .npy."""
    if cache_path.exists():
        E = np.load(cache_path)
        if len(E) == len(texts):
            return E
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(encoder)
    model = AutoModel.from_pretrained(encoder).to(dev).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok(texts[i:i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
    E = np.concatenate(out)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, E)
    return E
