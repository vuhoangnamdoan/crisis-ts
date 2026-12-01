"""Macro-F1 scoring, and a results table over saved runs.

    python -m roberta.evaluate        # mean ± std test macro-F1 over seeds
"""

import glob
import json
import os
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import f1_score

from .data import LABELS

RUN_DIR = "outputs/roberta"
MAIN_TASKS = ["useful", "urgent", "humanitarian"]


def macro_f1(task, y_true, y_pred):
    """Macro-F1 over all classes of the task; a class absent from the split scores 0."""
    labels = list(range(len(LABELS[task])))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


@torch.no_grad()
def predict(model, loader, device, amp):
    model.eval()
    y_true, y_pred = defaultdict(list), defaultdict(list)
    for ids, mask, win, labels in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(ids.to(device), mask.to(device), win.to(device))
        for t, lg in logits.items():
            y_pred[t] += lg.argmax(-1).cpu().tolist()
            y_true[t] += labels[t].tolist()
    return dict(y_true), dict(y_pred)


def score(tasks, y_true, y_pred):
    return {t: macro_f1(t, y_true[t], y_pred[t]) for t in tasks}


def table():
    rows = defaultdict(lambda: defaultdict(list))
    for path in glob.glob(os.path.join(RUN_DIR, "*", "*.json")):
        r = json.load(open(path))
        for t, f1 in r["test_f1"].items():
            rows[(r["modality"], r["setting"])][t].append(f1)

    lines = [f"{'modality':<11}{'setting':<15}" + "".join(f"{t:>16}" for t in MAIN_TASKS)]
    lines.append("-" * len(lines[0]))
    for (modality, setting), by_task in sorted(rows.items()):
        cells = [f"{100 * np.mean(v):6.2f} ± {100 * np.std(v):4.2f}" if (v := by_task.get(t)) else "-"
                 for t in MAIN_TASKS]
        lines.append(f"{modality:<11}{setting:<15}" + "".join(f"{c:>16}" for c in cells))
    lines.append("\ntest macro-F1 x 100, mean ± std over seeds")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(RUN_DIR, "results.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    table()
