"""Macro-F1 and the paired bootstrap for the gate rule.

Delta_X = (1/R) sum_r [ F1^(r)(T+S) - F1^(r)(T+X) ]; the CI comes from resampling test posts (same
resample for both arms and every draw r).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(y, p) -> float:
    return float(f1_score(y, p, average="macro"))


def paired_delta(y, pred_a, preds_b: list, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """pred_a: predictions of T+S (one array, or a list aligned with preds_b); preds_b: list over draws r."""
    y = np.asarray(y)
    A = pred_a if isinstance(pred_a, list) else [pred_a] * len(preds_b)
    A, B = [np.asarray(a) for a in A], [np.asarray(b) for b in preds_b]
    point = float(np.mean([macro_f1(y, a) - macro_f1(y, b) for a, b in zip(A, B)]))
    rng = np.random.default_rng(seed)
    n = len(y)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        boots[i] = np.mean([macro_f1(y[idx], a[idx]) - macro_f1(y[idx], b[idx]) for a, b in zip(A, B)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"delta": point, "ci_low": float(lo), "ci_high": float(hi), "n_test": int(n), "draws": len(B),
            "passes": bool(point > 0 and lo > 0)}
