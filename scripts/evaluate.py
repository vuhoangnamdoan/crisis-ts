"""Count what Path 1 gives the weather step, per event and in total, after stage 4 (sites).

    python scripts/evaluate.py                                   # outputs/runs/main
    python scripts/evaluate.py --original ../data/original/CrisisTS_Eng.csv   # also the original CrisisTS

Per event:
  tweets        tweets in the event window (normalize)
  linked        tweets with at least one site
  sites         site rows over all tweets (one tweet can have several)
  places        distinct places (GeoNames ids)
  locations     distinct weather locations: the ERA5 cell of a point site, or the outline of a region site
  windows       distinct weather windows: (location, last step); each is one 5-day 6-hourly ERA5 series
  local/county  sites by Reader level;  crisis/non_crisis  sites by role group

The original CrisisTS English CSV has one daily state-level window per row; it is counted by crisis
type (the CSV has no event column): rows, distinct texts, distinct days, distinct windows.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # so "import geoalign" works

from geoalign.store import load_config, run_root                    # noqa: E402

STEP_MS = int(load_config("weather.yaml").get("step_hours", 1)) * 3_600_000
COLS = ["tweets", "linked", "sites", "places", "locations", "windows", "local", "county", "crisis",
        "non_crisis"]


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path)] if path.exists() else []


def location_of(site: dict):
    return ("cell", *site["cell"]) if site.get("cell") else ("outline", site["site_id"])


def summarize(root: Path) -> dict[str, dict]:
    """{event: counts} plus "TOTAL"; distinct counts in TOTAL are over all events."""
    out, sets = {}, defaultdict(set)
    for path in sorted((root / "sites").glob("*.jsonl")):
        event = path.stem
        step = {r["tweet_id"]: r["tweet_time_ms"] // STEP_MS for r in read(root / "normalize" / path.name)}
        c = dict.fromkeys(COLS, 0)
        c["tweets"] = len(step)
        places, locs, wins = set(), set(), set()
        for r in read(path):
            if not r["sites"]:
                continue
            c["linked"] += 1
            for s in r["sites"]:
                c["sites"] += 1
                c[s["level"]] = c.get(s["level"], 0) + 1
                c[s.get("group") or "non_crisis"] += 1
                loc = location_of(s)
                places.add(s["site_id"])
                locs.add(loc)
                wins.add((loc, step[r["tweet_id"]]))
        c["places"], c["locations"], c["windows"] = len(places), len(locs), len(wins)
        sets["places"] |= places
        sets["locations"] |= locs
        sets["windows"] |= wins
        out[event] = c
    total = {k: sum(c[k] for c in out.values()) for k in COLS}
    total.update({k: len(v) for k, v in sets.items()})
    out["TOTAL"] = total
    return out


def original(csv_path: Path) -> dict[str, dict]:
    csv.field_size_limit(sys.maxsize)
    by = defaultdict(lambda: {"rows": 0, "texts": set(), "days": set(), "windows": set()})
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            for key in (r["Crisis_Type"], "TOTAL"):
                b = by[key]
                b["rows"] += 1
                b["texts"].add(r["Text"])
                b["days"].add(r["Date"])
                b["windows"].add(r["Window"])
    return {k: {"rows": b["rows"], "texts": len(b["texts"]), "days": len(b["days"]),
                "windows": len(b["windows"])} for k, b in by.items()}


def table(rows: dict[str, dict], cols: list[str], first: str) -> str:
    w = max(len(first), *(len(k) for k in rows))
    lines = [f"{first:<{w}}  " + "  ".join(f"{c:>10}" for c in cols)]
    for k, c in rows.items():
        lines.append(f"{k:<{w}}  " + "  ".join(f"{c.get(x, 0):>10}" for x in cols))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main", help="run folder under outputs/runs/ (default: main)")
    ap.add_argument("--original", type=Path, help="original CrisisTS_Eng.csv, to count it too")
    args = ap.parse_args()
    root = run_root(args.run)
    if not (root / "sites").exists():
        sys.exit(f"no stage 4 output in {root / 'sites'}: run stages 3 and 4 first")
    print(f"Path 1 ({root})\n" + table(summarize(root), COLS, "event"))
    if args.original:
        print(f"\nOriginal CrisisTS ({args.original})\n"
              + table(original(args.original), ["rows", "texts", "days", "windows"], "crisis_type"))


if __name__ == "__main__":
    main()
