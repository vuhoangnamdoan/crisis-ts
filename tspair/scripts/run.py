"""Run pairing stages for one dataset.

    python -m tspair.scripts.run --run pilot --dataset wnut2020 --stages anchors resolve
    # then discovery + review (tspair.scripts.discover, tspair.scripts.registry), then:
    python -m tspair.scripts.run --run pilot --dataset wnut2020 --stages select retrieve align audit --anchor-type place

--limit N runs on the first N posts (a small end-to-end check before a full run; use its own --run name).
"""

from __future__ import annotations

import argparse
import json

from .. import data
from ..pipeline import ORDER, Ctx
from ..stages import align, anchors, audit, resolve, retrieve, select

LLM_STAGES = {"anchors", "select"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--stages", nargs="+", choices=ORDER, required=True)
    ap.add_argument("--anchor-type", default=None, help="anchor type to pair (select stage), e.g. place or ticker")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    posts = data.load(a.dataset)
    if a.limit:
        posts = posts[: a.limit]
    llm = None
    if LLM_STAGES & set(a.stages):
        from ..llm import LLM
        llm = LLM()
        llm.health_check(sorted(set(llm.config["models"].values())))
    ctx = Ctx(a.run, llm=llm)
    if llm is not None:
        llm.cache = ctx.cache
    for st in [s for s in ORDER if s in a.stages]:
        if st == "anchors":
            out = anchors.run(ctx, posts)
        elif st == "resolve":
            out = resolve.run(ctx, posts)
        elif st == "select":
            if not a.anchor_type:
                raise SystemExit("--anchor-type is needed for select")
            out = select.run(ctx, a.dataset, a.anchor_type)
        elif st == "retrieve":
            out = retrieve.run(ctx, posts, a.dataset)
        elif st == "align":
            out = align.run(ctx, posts, a.dataset)
        else:
            out = audit.run(ctx, posts, a.dataset)
        print(f"[{st}]", json.dumps(out, default=str))


if __name__ == "__main__":
    main()
