"""Review the registry (human in the loop). Cards are per domain (registry/cards/<domain>/); checks, approval
and the frozen lock file are per dataset.

    python -m tspair.scripts.registry list    <dataset>                 # cards of the dataset's domain, status for it
    python -m tspair.scripts.registry show    <dataset> <card_id>
    python -m tspair.scripts.registry check   <dataset> <card_id|all> --run pilot   # D3 for this dataset
    python -m tspair.scripts.registry approve <dataset> <card_id> [--note ...]
    python -m tspair.scripts.registry reject  <dataset> <card_id> [--note ...]
    python -m tspair.scripts.registry freeze  <dataset>
"""

from __future__ import annotations

import argparse
import json

import yaml

from .. import data
from ..discovery import anchors_view as V
from ..discovery import registry as R
from ..discovery.validate import check_card
from ..pipeline import Ctx
from ..store import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "show", "check", "approve", "reject", "freeze"])
    ap.add_argument("dataset")
    ap.add_argument("card_id", nargs="?")
    ap.add_argument("--note", default="")
    ap.add_argument("--run", default="pilot")
    a = ap.parse_args()
    if a.cmd == "list":
        for c in R.load_all(a.dataset):
            e = R.entry(c, a.dataset)
            fails = [k for k, v in (e.get("checks") or {}).items() if v["result"] == "fail"]
            print(f"{R.status(c, a.dataset):>9}  {c['id']:<40} {c['anchor_type']:<10} {c['id_match']['scheme']:<7} "
                  f"{c['access']:<9} {c.get('origin', ''):<10} fails={fails}")
    elif a.cmd == "show":
        print(yaml.safe_dump(R.load(a.dataset, a.card_id), sort_keys=False, allow_unicode=True))
    elif a.cmd == "check":
        cfg = load_config("discovery.yaml")
        ctx = Ctx(a.run)
        posts = data.load(a.dataset)
        dates = [data.post_date(p) for p in posts]
        res = ctx.store("resolve").read_map(a.dataset)
        ids = [c["id"] for c in R.load_all(a.dataset)] if a.card_id == "all" else [a.card_id]
        for cid in ids:
            card = R.load(a.dataset, cid)
            sample = V.frequent(res, card["anchor_type"], card["id_match"]["scheme"], cfg["sample_anchors"],
                                card["id_match"])
            if not sample and card["id_match"]["scheme"] != "global":
                print(f"{cid}: no resolved {card['anchor_type']} anchors at level {card['id_match']['scheme']} "
                      f"in run {a.run!r} (run stages anchors and resolve first)")
            if card.get("origin") == "human":
                card.setdefault("provenance", {})["uncited_urls"] = []
            chk = check_card(card, sample, dates, cfg, ctx.cache)
            R.record_checks(card, a.dataset, chk)
            R.save(card)
            print(f"{cid}: {'checked' if chk['passed'] else 'failed'}")
            print(json.dumps(chk["checks"], indent=1))
    elif a.cmd in ("approve", "reject"):
        R.set_status(a.dataset, a.card_id, "approved" if a.cmd == "approve" else "rejected", a.note)
        print(f"{a.card_id}: {a.cmd}d for {a.dataset}")
    elif a.cmd == "freeze":
        print(R.freeze(a.dataset))

if __name__ == "__main__":
    main()
