"""Split: decide which Reader mentions go on to Path 1 (config/levels.yaml).

- Out-of-window tweet (normalize ``in_window`` false) -> no mention goes on; ``tweet_reason`` = out_of_window.
- A ``local`` or ``county`` mention -> Path 1, whatever its role: the gazetteer step (stage 2) keeps or
  drops it by its role group and lists its candidate rows; the Resolver (stage 3) picks a row where needed.
- A larger place that is the qualifier of another mention ("South Carolina" in "Florence, South
  Carolina") is not a site of its own: dropped as ``qualifier``.
- Any other ``large`` place (state, region, country, continent) -> dropped as ``level_large``.
"""

from __future__ import annotations

from .. import levels as L
from ..records import ReaderOutput, RouterOutput
from . import new_counts, pending_by_event, upstream


def route(reader: ReaderOutput, in_window: bool = True) -> RouterOutput:
    out = RouterOutput(tweet_id=reader.tweet_id)
    if not in_window:
        out.tweet_reason = "out_of_window"
        return out
    qualifiers = {m.qualifier.strip().lower() for m in reader.mentions if m.qualifier}
    for i, m in enumerate(reader.mentions):
        if L.searched(m.level):
            out.path1.append({"mention_idx": i, "level": m.level})
        elif m.text.strip().lower() in qualifiers:
            out.dropped.append({"mention_idx": i, "reason": "qualifier"})
        else:
            out.dropped.append({"mention_idx": i, "reason": f"level_{m.level}"})
    return out


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    store = ctx.store("router")
    for event, items in pending_by_event(ctx, "router", tweets).items():
        for t in items:
            r = route(readers[t.tweet_id], norm[t.tweet_id].in_window)
            store.append(event, [r])
            counts["path1_mentions"] += len(r.path1)
            if r.tweet_reason:
                counts[r.tweet_reason] += 1
            for d in r.dropped:
                counts[d["reason"]] += 1
    return dict(counts)
