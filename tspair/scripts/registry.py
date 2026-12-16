"""Review the registry (human in the loop).

    python -m tspair.scripts.registry list   <dataset>
    python -m tspair.scripts.registry show   <dataset> <card_id>
    python -m tspair.scripts.registry check  <dataset> <card_id> --run pilot   # rerun D3 after you edit a card
    python -m tspair.scripts.registry approve <dataset> <card_id> [--note ...]
    python -m tspair.scripts.registry reject  <dataset> <card_id> [--note ...]
    python -m tspair.scripts.registry freeze <dataset>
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
            fails = [k for k, v in (c.get("checks") or {}).items() if v["result"] == "fail"]
            print(f"{c['status']:>9}  {c['id']:<45} {c['anchor_type']:<12} {c['id_match']['scheme']:<7} "
                  f"{c['access']:<9} fails={fails}")
    elif a.cmd == "show":
        print(yaml.safe_dump(R.load(a.dataset, a.card_id), sort_keys=False, allow_unicode=True))
    elif a.cmd == "check":
        cfg = load_config("discovery.yaml")
        ctx = Ctx(a.run)
        card = R.load(a.dataset, a.card_id)
        posts = data.load(a.dataset)
        res = ctx.store("resolve").read_map(a.dataset)
        sample = V.frequent(res, card["anchor_type"], card["id_match"]["scheme"], cfg["sample_anchors"])
        card.setdefault("provenance", {})["uncited_urls"] = [] if card.get("origin") == "human" else \
            card.get("provenance", {}).get("uncited_urls", [])
        chk = check_card(card, sample, [data.post_date(p) for p in posts], cfg, ctx.cache)
        card["checks"], card["status"] = chk["checks"], "checked" if chk["passed"] else "failed"
        R.save(card)
        print(json.dumps(chk, indent=1))
    elif a.cmd in ("approve", "reject"):
        R.set_status(a.dataset, a.card_id, "approved" if a.cmd == "approve" else "rejected", a.note)
        print(f"{a.card_id}: {a.cmd}d")
    elif a.cmd == "freeze":
        print(R.freeze(a.dataset))


if __name__ == "__main__":
    main()
