"""Path 1 stages. Each module has ``run(ctx, tweets) -> counts`` and writes one record per tweet."""

from __future__ import annotations

from collections import Counter, defaultdict

from ..records import LookupOutput, Normalized, ReaderOutput, ResolverOutput, RouterOutput, from_dict

RECORD_TYPES = {"normalize": Normalized, "reader": ReaderOutput, "router": RouterOutput,
                "resolver": ResolverOutput, "lookup": LookupOutput}


def upstream(ctx, stage: str, tweets) -> dict:
    """tweet_id -> typed record of ``stage`` for these tweets."""
    raw = ctx.store(stage).read_all(sorted({t.event for t in tweets}))
    cls = RECORD_TYPES[stage]
    return {t.tweet_id: from_dict(cls, raw[t.tweet_id]) for t in tweets if t.tweet_id in raw}


def pending_by_event(ctx, stage: str, tweets) -> dict[str, list]:
    out = defaultdict(list)
    for t in ctx.store(stage).pending(tweets):
        out[t.event].append(t)
    return out


def new_counts() -> Counter:
    return Counter()
