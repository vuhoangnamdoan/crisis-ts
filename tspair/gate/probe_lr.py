"""L1 probe: standardise, logistic regression, C chosen on validation macro-F1."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .stats import macro_f1


def fit_predict(X: np.ndarray, y: np.ndarray, split: np.ndarray, C_grid, seed: int = 0) -> np.ndarray | None:
    """Predictions for the test rows (NaN rows of X are left out of training and return -1)."""
    ok = ~np.isnan(X).any(axis=1)
    tr, va, te = (split == "train") & ok, (split == "val") & ok, split == "test"
    if tr.sum() < 10 or va.sum() < 5 or len(np.unique(y[tr])) < 2:
        return None
    sc = StandardScaler().fit(X[tr])
    Z = np.nan_to_num(sc.transform(np.nan_to_num(X)))
    best, best_c = -1.0, C_grid[0]
    for C in C_grid:
        m = LogisticRegression(C=C, max_iter=3000, random_state=seed).fit(Z[tr], y[tr])
        f = macro_f1(y[va], m.predict(Z[va]))
        if f > best:
            best, best_c = f, C
    m = LogisticRegression(C=best_c, max_iter=3000, random_state=seed).fit(Z[tr | va], y[tr | va])
    pred = np.full(te.sum(), -1)
    te_ok = ok[te]
    pred[te_ok] = m.predict(Z[te][te_ok])
    return pred
