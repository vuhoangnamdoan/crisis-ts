"""Stage 3: choose the series per (dataset, anchor type) from the frozen registry.

Code filter: approved cards for this anchor type whose coverage check passed. If more than one: when every card
has a ``priority`` (hand-written registry cards), they are ordered by it (lowest first); otherwise the LLM orders
them (reason per card); retrieval then uses, per post, the first card the anchor can be mapped to (a county
anchor can use a county card or, failing that, a country card). Output ``<run>/select/<dataset>.json``;
you may edit it before retrieval.
"""

from __future__ import annotations

import json

from .. import data, llm
from ..discovery import registry as R


def run(ctx, dataset: str, anchor_type: str) -> dict:
    lock = R.frozen(dataset)
    cards = [c for c in lock["cards"].values() if c["anchor_type"] == anchor_type
             and (c.get("checks", {}).get("coverage", {}).get("result") == "pass")]
    if not cards:
        raise SystemExit(f"no approved {anchor_type} card for {dataset} in the frozen registry")
    order = [{"id": c["id"], "reason": "only approved card"} for c in cards]
    if len(cards) > 1 and all(c.get("priority") is not None for c in cards):
        order = [{"id": c["id"], "reason": f"card priority {c['priority']}"}
                 for c in sorted(cards, key=lambda c: (c["priority"], c["id"]))]
    elif len(cards) > 1:
        dcard = data.dataset_card(dataset)
        src = "\n".join(f"- id={c['id']}: {c['name']} | level {c['id_match']['scheme']} | area {c['area']} | "
                        f"variables {[v['name'] for v in c['variables']]}" for c in cards)
        payload = {"card": json.dumps(dcard), "anchor_type": anchor_type, "sources": src}
        sch = llm.schema("select")
        sch["properties"]["order"]["items"]["properties"]["id"]["enum"] = [c["id"] for c in cards]
        res = ctx.llm.call("select", payload, llm.render("select", **payload), sch)
        if res.data:
            seen, order = set(), []
            for o in res.data["order"]:
                if o["id"] not in seen:
                    seen.add(o["id"])
                    order.append(o)
            order += [{"id": c["id"], "reason": "not ordered by the model"} for c in cards if c["id"] not in seen]
    out = {"dataset": dataset, "anchor_type": anchor_type, "registry_version": lock["registry_version"],
           "order": order}
    path = ctx.root / "select" / f"{dataset}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    return out
