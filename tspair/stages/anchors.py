"""Stage 1: anchor extraction (LLM, label-blind).

The model sees the post text, its posting date and the collection's domain. It never sees the label.
Checks in code (failed anchors are dropped with a reason code):
- type and role in the allowed sets;
- the quote occurs in the post (case, whitespace and curly vs straight quotes and dashes ignored);
- the anchor text has at least one letter (bare numbers, prices and percentages are not anchors);
- a ticker's quote is a cashtag or has no lower-case letters ("Tesla" or "bitcoin" typed as ticker is dropped). Anchors given as metadata
(StockEmotions ``ticker``) are added first with ``source = "metadata"``.
"""

from __future__ import annotations

import re

from .. import llm
from ..data import post_date
from ..records import ANCHOR_TYPES, ROLES, Anchor, AnchorOutput
from ..store import load_config, to_dict
from . import in_parallel, new_counts, unique

STAGE = "anchors"
_WS = re.compile(r"\s+")


_PUNCT = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
                        "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
                        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                        "\u2026": "...", "\u00a0": " "})
_LETTER = re.compile(r"[^\W\d_]")


def _norm(s: str) -> str:
    return _WS.sub(" ", s.translate(_PUNCT)).strip().lower()


def ticker_quote_ok(quote: str) -> bool:
    q = quote.strip()
    return "$" in q or not any(c.islower() for c in q)


def quote_in_text(quote: str, text: str) -> bool:
    return bool(quote.strip()) and _norm(quote) in _norm(text)


def build_output(post, data: dict | None) -> AnchorOutput:
    anchors = [Anchor(type=g["type"], text=g["text"], quote="", role="subject", source="metadata")
               for g in post.given_anchors]
    if data is None:
        return AnchorOutput(post.post_id, [to_dict(a) for a in anchors], abstain=not anchors, valid=False,
                            dropped=[{"text": "", "reason": "invalid_output"}])
    dropped = []
    seen = {(a.type, a.text.lower()) for a in anchors}
    for a in data.get("anchors", []):
        if a.get("type") not in ANCHOR_TYPES or a.get("role") not in ROLES:
            dropped.append({"text": a.get("text", ""), "reason": "bad_type_or_role"})
            continue
        if not quote_in_text(a.get("quote", ""), post.text):
            dropped.append({"text": a.get("text", ""), "reason": "quote_not_in_text"})
            continue
        if not _LETTER.search(a.get("text", "")):
            dropped.append({"text": a.get("text", ""), "reason": "no_letters"})
            continue
        if a["type"] == "ticker" and not ticker_quote_ok(a["quote"]):
            dropped.append({"text": a.get("text", ""), "reason": "ticker_not_symbol"})
            continue
        text = a["text"].strip().lstrip("$") if a["type"] == "ticker" else a["text"].strip()
        text = text.upper() if a["type"] == "ticker" else text
        key = (a["type"], text.lower())
        if key in seen:
            continue
        seen.add(key)
        anchors.append(Anchor(a["type"], text, a["quote"].strip(), a["role"], (a.get("qualifier") or "").strip()))
    return AnchorOutput(post.post_id, [to_dict(a) for a in anchors], abstain=not anchors, dropped=dropped)


def run(ctx, posts) -> dict:
    counts = new_counts()
    store = ctx.store(STAGE)
    sch = llm.schema(STAGE)
    cards = load_config("datasets.yaml")
    by_ds = {}
    for p in store.pending(unique(posts)):
        by_ds.setdefault(p.dataset, []).append(p)
    for ds, items in by_ds.items():
        domain = cards[ds]["domain"]

        def call(p):
            payload = {"text": p.text, "date": post_date(p), "domain": domain}   # no label
            return ctx.llm.call(STAGE, payload, llm.render(STAGE, **payload), sch)

        for p, res in in_parallel(ctx, items, call):
            if res.no_reply:
                counts["no_reply"] += 1
                continue
            out = build_output(p, res.data)
            out.model, out.cached = res.model, res.cached
            store.append(ds, [out])
            counts["posts"] += 1
            counts["anchors"] += len(out.anchors)
            counts["dropped"] += len(out.dropped)
            counts["invalid_output"] += int(not out.valid)
            counts["abstain"] += int(out.abstain)
    return dict(counts)
