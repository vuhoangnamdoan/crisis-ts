"""Where posts drop out of pairing, per label. Works after stages 1-2; adds the retrieve/align steps when they ran.

    python -m tspair.scripts.funnel --run pilot --dataset crisislext26 [--levels city admin2 admin1]

Each post is counted once, at the first step it fails:
  no_anchor_record   stage 1 has no record for it
  no_anchor          stage 1 returned no anchor (abstained or found none)
  no_place           anchors, but none of type place (ticker for datasets with given tickers)
  unresolved:<why>   place anchors, none resolved (ambiguous_admin1, no_country_qualifier, ...)
  country_only       resolved only to a country (too coarse for a point source)
  no_point           resolved, but the gazetteer has no point at the allowed levels
  candidate          has a usable primary anchor (before stage 3)
then, if stages 4-5 ran: the retrieve / align reason (outside_coverage, no_station_within_radius, fetch_failed,
window_mostly_missing) or paired.
Writes <run>/audit/<dataset>_funnel.md.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from .. import data
from ..discovery.anchors_view import POINT_LEVELS
from ..pipeline import Ctx
from ..stages import unique


def step_of(pid, anc, res, levels) -> str:
    a = anc.get(pid)
    if a is None:
        return "no_anchor_record"
    if not a["anchors"]:
        return "no_anchor"
    r = res.get(pid)
    if r is None:
        return "no_resolve_record"
    if r["primary"] is not None and r["resolved"][r["primary"]]["type"] != "place":
        return "candidate"                                   # given anchor (e.g. ticker)
    places = [x for x in a["anchors"] if x["type"] == "place"]
    if not places:
        return "no_place"
    pl = [x for x in r["resolved"] if x["type"] == "place"]
    if not pl:
        why = Counter(u["reason"] for u in r["unresolved"] if a["anchors"][u["anchor_index"]]["type"] == "place")
        return f"unresolved:{why.most_common(1)[0][0]}" if why else "unresolved"
    prim = r["resolved"][r["primary"]]
    if prim["level"] == "country" and "country" not in levels:
        return "country_only"
    if not prim.get("point") or prim["point"]["src"] not in levels:
        return "no_point"
    return "candidate"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--levels", nargs="+", default=list(POINT_LEVELS),
                    help="point kinds the series source accepts (city admin2 admin1 country)")
    a = ap.parse_args()
    ctx = Ctx(a.run)
    posts = unique(data.load(a.dataset))
    anc = ctx.store("anchors").read_map(a.dataset)
    res = ctx.store("resolve").read_map(a.dataset)
    al = ctx.store("align").read_map(a.dataset)
    tab = defaultdict(Counter)
    for p in posts:
        s = step_of(p.post_id, anc, res, a.levels)
        if s == "candidate" and al:
            r = al.get(p.post_id)
            s = "paired" if r and r["paired"] else (r["reason"] if r else "not_aligned")
        tab[s][p.label] += 1
    labels = sorted({p.label for p in posts})
    n_lab = Counter(p.label for p in posts)
    order = ["no_anchor_record", "no_anchor", "no_place"] + sorted(k for k in tab if k.startswith("unresolved")) + \
        ["country_only", "no_point", "candidate", "outside_coverage", "no_station_within_radius", "fetch_failed",
         "window_mostly_missing", "not_aligned", "paired"]
    order += [k for k in tab if k not in order]
    head = "| step | all | " + " | ".join(labels) + " |"
    lines = [f"# Pairing funnel: {a.dataset} (run {a.run})", "",
             f"Point levels accepted: {a.levels}. Each post counted once, at the step where it stops.", "",
             head, "|" + "---|" * (len(labels) + 2)]
    for k in [k for k in order if k in tab]:
        tot = sum(tab[k].values())
        cells = " | ".join(f"{tab[k][l]} ({tab[k][l] / n_lab[l]:.1%})" for l in labels)
        lines.append(f"| {k} | {tot} ({tot / len(posts):.1%}) | {cells} |")
    lines.append(f"| **total** | {len(posts)} | " + " | ".join(str(n_lab[l]) for l in labels) + " |")
    unpaired = sum(sum(c.values()) for k, c in tab.items() if k not in ("candidate", "paired"))
    lines += ["", f"Unpaired: {unpaired} / {len(posts)} ({unpaired / len(posts):.1%})"]
    out = ctx.root / "audit" / f"{a.dataset}_funnel.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")
    print(json.dumps({k: sum(v.values()) for k, v in tab.items()}))


if __name__ == "__main__":
    main()
