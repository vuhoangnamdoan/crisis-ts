"""Stages. Each module has ``run(ctx, posts) -> counts`` and writes one record per post."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed


def new_counts() -> Counter:
    return Counter()


def in_parallel(ctx, items, fn):
    """Yield ``(item, fn(item))`` as each finishes, with up to models.yaml ``parallel`` calls at once.
    The caller writes the results, so only one thread touches the output files."""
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


def unique(posts):
    """One post per post_id (WNUT-2020 repeats 13 IDs with identical text)."""
    seen, out = set(), []
    for p in posts:
        if p.post_id not in seen:
            seen.add(p.post_id)
            out.append(p)
    return out
