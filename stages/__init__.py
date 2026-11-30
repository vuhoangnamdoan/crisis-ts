"""Path 1 stages. Each module has ``run(ctx, tweets) -> counts`` and writes one record per tweet."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..records import GazetteerOutput, Normalized, ReaderOutput, ResolverOutput, RouterOutput, from_dict

RECORD_TYPES = {"normalize": Normalized, "reader": ReaderOutput, "router": RouterOutput,
                "gazetteer": GazetteerOutput, "resolver": ResolverOutput}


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


def in_parallel(ctx, items, fn):
    """Yield ``(item, fn(item))`` as each one finishes, with up to models.yaml ``parallel`` model calls at
    once (vLLM processes them together on the GPU). Results come back in finishing order; the caller
    writes them, so only one thread touches the output files. On an error, queued items are cancelled."""
    n = int(ctx.llm.config.get("parallel", 1)) if ctx.llm is not None else 1
    if n <= 1:
        for it in items:
            yield it, fn(it)
        return
    pool = ThreadPoolExecutor(max_workers=n)
    try:
        futures = {pool.submit(fn, it): it for it in items}
        for f in as_completed(futures):
            yield futures[f], f.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
