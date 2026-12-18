"""Write the linked dataset as a CrisisTS-style CSV (tab-separated), after stage 6 (link).

    python scripts/export_csv.py                        # outputs/runs/main -> <run>/CrisisTS_Eng_geoalign.csv
    python scripts/export_csv.py --root outputs/main    # a run folder copied elsewhere

One row per (tweet, site) with a complete weather window, like the original (one row per tweet and
matched place). The first 8 columns have the original names and meaning:
  Date                tweet date (UTC, YYYY-MM-DD)
  Text                tweet text as in HumAID
  Crisis_Type         event hazard (event_profiles.yaml): Hurricane | Wildfire | Flood | Earthquake
  Window              raw ERA5 values, shape (n_steps, n_features), written like the original numpy text
                      ("[[a b ...]\\n [ ... ]]"). Rows are 6-hourly steps, oldest first; the last step ends
                      at or before the tweet time. Columns follow FEATURES below. Not scaled: fit any scaler
                      on the train split only. Values are as ERA5 on Earth Engine gives them: tp_mm can be
                      slightly below 0 (down to about -1e-5 mm); it is kept raw.
  label_humanitarian  HumAID class
  label_useful        useful | not_humanitarian
  label_urgent        urgent | not_urgent (rescue_volunteering_or_donation_effort) | not_humanitarian
  label_sudden        Sudden_Crisis (Wildfire, Earthquake) | Non_Sudden_Crisis | Not_Crisis_period
                      (not_humanitarian). The original code compares with 'WildFire' while its crisis type
                      is 'Wildfire', so its wildfires are Non_Sudden_Crisis; here they are Sudden_Crisis.
Extra columns follow: tweet_id, event, split, tweet_time, window_start, window_end (UTC, end stamps of the
first and last step), site_id, place, lat, lon, level, tier, group, roles, how.

A text can appear in several rows (one per site): split train/test by tweet_id. A JSON file next to the
CSV lists the feature order, units and window shape.
"""

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # so "import geoalign" works

from geoalign.store import CORPUS_DIR, event_profiles, load_config, load_tweets, run_root   # noqa: E402

FEATURES = [            # Window column order: stored name, unit
    ("tp_mm", "mm per step (sum of 6 hours)"),
    ("t2m_c", "deg C"),
    ("rh_pct", "%"),
    ("wind_speed_ms", "m/s"),
    ("wind_dir_deg", "deg, direction the mean wind blows from (0 = north)"),
    ("msl_hpa", "hPa"),
    ("sp_hpa", "hPa"),
    ("swvl1", "m3/m3, soil water 0-7 cm"),
]
ORIGINAL = ["Date", "Text", "Crisis_Type", "Window", "label_humanitarian", "label_useful", "label_urgent",
            "label_sudden"]
EXTRA = ["tweet_id", "event", "split", "tweet_time", "window_start", "window_end", "site_id", "place", "lat",
         "lon", "level", "tier", "group", "roles", "how"]
SUDDEN = {"Wildfire", "Earthquake"}


def labels(humaid: str, crisis_type: str) -> dict:
    """The original linker's label rules (Linker_Eng.py), with Wildfire counted as sudden."""
    if humaid == "not_humanitarian":
        return {"label_useful": "not_humanitarian", "label_urgent": "not_humanitarian",
                "label_sudden": "Not_Crisis_period"}
    return {"label_useful": "useful",
            "label_urgent": "not_urgent" if humaid == "rescue_volunteering_or_donation_effort" else "urgent",
            "label_sudden": "Sudden_Crisis" if crisis_type in SUDDEN else "Non_Sudden_Crisis"}


def window_text(values: dict) -> str:
    """(steps, features) as numpy-style text: rows in brackets, values separated by spaces, no commas."""
    cols = [values[name] for name, _ in FEATURES]
    rows = ["[" + " ".join(f"{col[i]:.6g}" for col in cols) + "]" for i in range(len(cols[0]))]
    return "[" + "\n ".join(rows) + "]"


def iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def build_rows(root: Path, corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    events = sorted(p.stem for p in (root / "link").glob("*.jsonl"))
    profiles = event_profiles()
    tweets = {t.tweet_id: t for t in load_tweets(events, corpus_dir)}
    rows = []
    for event in events:
        crisis_type = profiles[event]["hazard"]
        windows = {r["tweet_id"]: {w["site_idx"]: w for w in r["windows"]}
                   for r in read(root / "weather" / f"{event}.jsonl")}
        for r in read(root / "link" / f"{event}.jsonl"):
            if r["status"] != "linked":
                continue
            t = tweets[r["tweet_id"]]
            for ln in r["links"]:
                w = windows[ln["tweet_id"]][ln["site_idx"]]
                s = ln["site"]
                rows.append({
                    "Date": iso(ln["tweet_time_ms"])[:10], "Text": t.text, "Crisis_Type": crisis_type,
                    "Window": window_text(w["values"]), "label_humanitarian": t.humaid_class,
                    **labels(t.humaid_class, crisis_type),
                    "tweet_id": t.tweet_id, "event": event, "split": t.corpus_split,
                    "tweet_time": iso(ln["tweet_time_ms"]), "window_start": iso(w["start_ms"]),
                    "window_end": iso(w["end_ms"]), "site_id": s["site_id"], "place": s["name"],
                    "lat": s["lat"], "lon": s["lon"], "level": s["level"], "tier": s["tier"],
                    "group": s["group"], "roles": ",".join(s["roles"]), "how": s.get("how", ""),
                })
    return rows


def write(rows: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=ORIGINAL + EXTRA, delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    cfg = load_config("weather.yaml")
    meta = {"rows": len(rows), "window_shape": [int(cfg["window_hours"]) // int(cfg["step_hours"]), len(FEATURES)],
            "step_hours": int(cfg["step_hours"]), "source": cfg["collection"],
            "features": [{"name": n, "unit": u} for n, u in FEATURES]}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=["main"],
                    help="run folder(s) under outputs/runs/ (default: main). Several, e.g. 'main main_path2', "
                         "are written together to one CSV (a tweet is in one run only)")
    ap.add_argument("--root", type=Path, help="run folder path, instead of --run")
    ap.add_argument("--out", type=Path, help="CSV path (default: <first run folder>/CrisisTS_Eng_geoalign.csv; "
                                             "with several runs: CrisisTS_Eng_geoalign_<runs joined by +>.csv)")
    args = ap.parse_args()
    roots = [args.root] if args.root else [run_root(r) for r in args.run]
    for root in roots:
        if not (root / "link").exists():
            sys.exit(f"no stage 6 output in {root / 'link'}: run stage 6 first")
    name = "CrisisTS_Eng_geoalign.csv" if len(roots) == 1 else \
        f"CrisisTS_Eng_geoalign_{'+'.join(r.name for r in roots)}.csv"
    out = args.out or roots[0] / name
    rows = [r for root in roots for r in build_rows(root)]
    ids = [(r["tweet_id"], r["site_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        sys.exit("a (tweet, site) pair is in more than one run folder")
    write(rows, out)
    n_tweets = len({r["tweet_id"] for r in rows})
    print(f"{len(rows)} rows ({n_tweets} tweets) -> {out}\nfeatures -> {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
