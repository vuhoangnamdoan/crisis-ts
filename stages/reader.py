"""Reader: place mentions with level, role and qualifier.

The model writes each place as its standard name, the way a gazetteer lists it: nicknames and short
forms expanded ("Fort Mac" -> "Fort McMurray"), misspellings fixed, hashtags in words, words that are not
part of the name removed ("Houston area" -> "Houston"). The qualifier (the larger place that only locates
a mention) is written as a full name ("SC" -> "South Carolina"). So a mention need not appear in the
tweet as written; the gazetteer step (stage 2) looks up the mention text directly.

Not checked here (left for evaluation): whether a mention is really in the tweet, and how many HumAID
place labels the Reader finds. An output that fails the schema twice becomes an abstain with valid=False.
"""

from __future__ import annotations

from .. import llm
from ..records import LEVELS, ROLES, Mention, ReaderOutput
from . import in_parallel, new_counts, pending_by_event, upstream

STAGE = "reader"


def build_output(tweet_id: str, data: dict | None) -> ReaderOutput:
    if data is None:
        return ReaderOutput(tweet_id, abstain=True, valid=False, dropped=[{"text": "", "reason": "invalid_output"}])
    mentions = [Mention(m["text"].strip(), m["level"], m["role"], (m.get("qualifier") or "").strip())
                for m in data.get("mentions", [])
                if m.get("level") in LEVELS and m.get("role") in ROLES and m.get("text", "").strip()]
    return ReaderOutput(tweet_id, mentions, abstain=bool(data.get("abstain")) and not mentions)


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
            out = build_output(t.tweet_id, res.data)
            out.model, out.cached = res.model, res.cached
            store.append(event, [out])
            counts["tweets"] += 1
            counts["mentions"] += len(out.mentions)
            counts["invalid_output"] += int(not out.valid)
            counts["cached"] += int(res.cached)
    return dict(counts)
