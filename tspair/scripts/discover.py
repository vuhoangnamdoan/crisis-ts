"""Tool discovery for one (dataset, anchor type): D1 queries + search, D2 card drafts, D3 checks.

    python -m tspair.scripts.discover --run pilot --dataset wnut2020 --anchor-type place

Needs stages anchors and resolve done for the dataset (examples and test anchors come from them).
Writes cards to registry/cards/<dataset>/ (status checked or failed) and a log of every candidate to
outputs/runs/<run>/discovery/<dataset>_<anchor_type>.jsonl. Then review with ``tspair.scripts.registry``.
"""

from __future__ import annotations

import argparse
import json

from .. import data
from ..discovery import anchors_view as V
from ..discovery import card as C
from ..discovery import registry as R
from ..discovery.search import page_text, search
from ..discovery.validate import check_card
from ..llm import LLM
from ..pipeline import Ctx
from ..store import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--anchor-type", required=True)
    ap.add_argument("--queries", nargs="*", help="extra queries you add (human in the loop)")
    args = ap.parse_args()

    cfg = load_config("discovery.yaml")
    ctx = Ctx(args.run, llm=LLM())
    ctx.llm.cache = ctx.cache
    posts = data.load(args.dataset)
    dcard = data.dataset_card(args.dataset, posts)
    res = ctx.store("resolve").read_map(args.dataset)
    if not res:
        raise SystemExit("run stages anchors and resolve first")
    dates = [data.post_date(p) for p in posts]

    q = C.queries(ctx, dcard, args.anchor_type, V.names(res, args.anchor_type))
    queries = q["queries"] + (args.queries or [])
    print("queries:", queries, "| variables:", q["variables"])
    cands, errors = search(queries, cfg, ctx.cache)
    print(f"{len(cands)} candidates; backend errors: {len(errors)}")

    log = ctx.root / "discovery" / f"{args.dataset}_{args.anchor_type}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(log, "w") as fh:
        fh.write(json.dumps({"queries": queries, "variables": q["variables"], "errors": errors}) + "\n")
        for cand in cands:
            page = page_text(cand, ctx.cache, cfg["page_chars"])
            out = C.draft(ctx, dcard, args.anchor_type, cand, page)
            rec = {"candidate": {k: cand.get(k) for k in ("backend", "query", "title", "url")},
                   "usable": out.get("usable"), "reason": out.get("reason")}
            if out.get("usable") and out.get("card"):
                card = C.to_registry_card(out["card"], args.dataset, args.anchor_type, cand, page)
                sample = V.frequent(res, args.anchor_type, card["id_match"]["scheme"], cfg["sample_anchors"])
                chk = check_card(card, sample, dates, cfg, ctx.cache)
                card["checks"] = chk["checks"]
                card["status"] = "checked" if chk["passed"] else "failed"
                path = R.save(card)
                rec.update(card=card["id"], status=card["status"], path=str(path))
                n_ok += chk["passed"]
            fh.write(json.dumps(rec, default=str) + "\n")
            print(f"  [{rec.get('status', 'not usable'):>10}] {cand['title'][:70]}")
    known = (load_config_known() or {}).get(args.dataset, [])
    print(f"{n_ok} cards passed the checks; log: {log}")
    if known:
        print("recall vs known sources:", json.dumps(R.recall(args.dataset, known), indent=1))


def load_config_known():
    import yaml
    from ..store import REGISTRY_DIR
    p = REGISTRY_DIR / "known_sources.yaml"
    return yaml.safe_load(p.read_text()) if p.exists() else {}


if __name__ == "__main__":
    main()
