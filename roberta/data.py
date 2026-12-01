"""Load the geoalign CSV and split it: test = HOLDOUT crisis type, train/dev = HumAID split of the rest."""

import numpy as np
import pandas as pd

CSV_PATH = "outputs/main/CrisisTS_Eng_geoalign.csv"
HOLDOUT = "Flood"   # smallest crisis type in the dataset

LABELS = {
    "useful": ["not_humanitarian", "useful"],
    "urgent": ["not_humanitarian", "not_urgent", "urgent"],
    "humanitarian": [
        "not_humanitarian",
        "caution_and_advice",
        "displaced_people_and_evacuations",
        "infrastructure_and_utility_damage",
        "injured_or_dead_people",
        "missing_or_found_people",
        "requests_or_urgent_needs",
        "rescue_volunteering_or_donation_effort",
    ],
    "sudden": ["Not_Crisis_period", "Non_Sudden_Crisis", "Sudden_Crisis"],
}


def parse_window(cell):
    values = np.array(cell.replace("[", " ").replace("]", " ").split(), dtype=np.float32)
    return values.reshape(cell.count("[") - 1, -1)


def load_splits(path=CSV_PATH):
    df = pd.read_csv(path, sep="\t")
    windows = np.stack([parse_window(w) for w in df.Window])
    test = (df.Crisis_Type == HOLDOUT).to_numpy()
    masks = {"train": ~test & (df.split == "train").to_numpy(),
             "dev": ~test & (df.split == "dev").to_numpy(),
             "test": test}

    mean = windows[masks["train"]].mean((0, 1))
    std = windows[masks["train"]].std((0, 1)) + 1e-6
    windows = (windows - mean) / std

    splits = {}
    for name, m in masks.items():
        splits[name] = {
            "text": df.Text[m].tolist(),
            "window": windows[m],
            "labels": {t: df[f"label_{t}"][m].map({c: i for i, c in enumerate(names)}).to_numpy()
                       for t, names in LABELS.items()},
        }
    return splits
