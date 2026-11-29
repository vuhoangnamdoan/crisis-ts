"""Reader: place mentions with level, role and qualifier.

The model returns mention text only. Code finds each text in the clean tweet (left to right, no
overlap, case-insensitive) and sets the offsets; a text not found in the tweet is dropped
(``hallucinated_mention``). A qualifier (the larger place that only locates a mention, e.g. "South
Carolina" in "Florence, South Carolina") must also be in the tweet, else it is cleared
(``hallucinated_qualifier``). An output that fails the schema twice becomes an abstain with valid=False.

Recall check: the corpus has HumAID place labels (``location_mentions``). The run counts how many of them
the Reader also found (``gold_*``), all labels and the labels below state level (``gold_local_*``). A label
counts as found when it and a Reader mention contain one another, ignoring case, spaces and "#".
"""

from __future__ import annotations

import re

from .. import llm
from ..records import LEVELS, ROLES, Mention, ReaderOutput
from . import in_parallel, new_counts, pending_by_event, upstream

STAGE = "reader"
LARGE_TYPES = {"State", "Country", "Continent", "Other locations"}      # HumAID label types above county
_NON_ALNUM = re.compile(r"[^a-z0-9]")


def _key(text: str) -> str:
    return _NON_ALNUM.sub("", text.lower())


def recall_counts(gold: list[dict], mentions: list[Mention]) -> dict:
    """How many HumAID labels the Reader found: gold, gold_found, gold_local, gold_local_found."""
    found_keys = [k for k in (_key(m.text) for m in mentions) if len(k) >= 3]
    out = {"gold": 0, "gold_found": 0, "gold_local": 0, "gold_local_found": 0}
    for g in gold:
        k = _key(g.get("text", ""))
        if len(k) < 3:
            continue
        hit = any(k in f or f in k for f in found_keys)
        local = g.get("type") not in LARGE_TYPES
        out["gold"] += 1
        out["gold_found"] += hit
        out["gold_local"] += local
        out["gold_local_found"] += hit and local
    return out


def locate(text: str, mentions: list[str]) -> list[tuple[int, int] | None]:
    """Offsets of each mention in ``text``: first free occurrence, case-insensitive; None if absent."""
    low, used, out = text.lower(), [], []
    for m in mentions:
        needle, start, found = m.lower(), 0, None
        while needle:
            i = low.find(needle, start)
            if i < 0:
                break
            span = (i, i + len(needle))
            if all(span[1] <= a or span[0] >= b for a, b in used):
                found = span
                break
            start = i + 1
        if found:
            used.append(found)
        out.append(found)
    return out


def build_output(tweet_id: str, clean_text: str, data: dict | None) -> ReaderOutput:
    if data is None:
        return ReaderOutput(tweet_id, abstain=True, valid=False, dropped=[{"text": "", "reason": "invalid_output"}])
    raw = [m for m in data.get("mentions", []) if m.get("level") in LEVELS and m.get("role") in ROLES]
    texts = [m["text"].strip() for m in raw]
    spans = locate(clean_text, texts)
    mentions, dropped = [], []
    low = clean_text.lower()
    for m, txt, span in zip(raw, texts, spans):
        if span is None:
            dropped.append({"text": txt, "reason": "hallucinated_mention"})
            continue
        qual = (m.get("qualifier") or "").strip()
        if qual:
            i = low.find(qual.lower())
            if i < 0:
                dropped.append({"text": qual, "reason": "hallucinated_qualifier"})
                qual = ""
            else:
                qual = clean_text[i:i + len(qual)]
        mentions.append(Mention(clean_text[span[0]:span[1]], span[0], span[1], m["level"], m["role"], qual))
    return ReaderOutput(tweet_id, mentions, abstain=bool(data.get("abstain")) and not mentions,
                        dropped=dropped)


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    store = ctx.store(STAGE)
    sch = llm.schema(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        summary = ctx.event_summary(event)
        todo = []
        for t in items:
            if not norm[t.tweet_id].in_window:          # input filter: no model call
                store.append(event, [ReaderOutput(t.tweet_id, abstain=True,
                                                  dropped=[{"text": "", "reason": "out_of_window"}])])
                counts["out_of_window"] += 1
            else:
                todo.append(t)

        def read(t):
            clean = norm[t.tweet_id].clean_text
            payload = {"tweet": clean, "event_summary": summary}
            return ctx.llm.call(STAGE, payload, llm.render(STAGE, **payload), sch)

        for t, res in in_parallel(ctx, todo, read):
            if res.no_reply:                            # not written: the next run sends it again
                counts["no_reply"] += 1
                continue
            out = build_output(t.tweet_id, norm[t.tweet_id].clean_text, res.data)
            out.model, out.cached = res.model, res.cached
            store.append(event, [out])
            counts["tweets"] += 1
            counts["mentions"] += len(out.mentions)
            counts["invalid_output"] += int(not out.valid)
            counts["hallucinated_mention"] += sum(d["reason"] == "hallucinated_mention" for d in out.dropped)
            counts["cached"] += int(res.cached)
            for k, v in recall_counts(t.location_mentions, out.mentions).items():
                counts[k] += v
    if counts["gold"]:
        counts["recall"] = round(counts["gold_found"] / counts["gold"], 3)
    if counts["gold_local"]:
        counts["recall_local"] = round(counts["gold_local_found"] / counts["gold_local"], 3)
    return dict(counts)
