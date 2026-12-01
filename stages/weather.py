"""Weather stage: one 6-hourly ERA5 window per linked site.

Only tweets whose sites status is ``linked`` get windows; others are written as ``skipped`` so the
stage stays complete for every tweet. A window with any missing step is kept with ``complete=False``;
the link stage drops it.

Tweets are fetched in parallel (weather.yaml ``parallel`` Earth Engine requests at once); one thread
writes the results. A tweet whose fetch fails (network, quota) is not written, so the next run tries it
again; finished fetches are in the cache. Progress lines give the windows done, the rate and the time left.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..records import SitesOutput, WeatherOutput, WeatherWindow, from_dict
from . import new_counts, pending_by_event, upstream

STAGE = "weather"
PROGRESS_EVERY = 50        # windows
MAX_ERRORS_SHOWN = 5


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    raw_sites = ctx.store("sites").read_all(sorted({t.event for t in tweets}))
    store = ctx.store(STAGE)
    pending = pending_by_event(ctx, STAGE, tweets)

    jobs = []                                              # (event, tweet, SitesOutput) to fetch
    for event, items in pending.items():
        for t in items:
            so = from_dict(SitesOutput, raw_sites[t.tweet_id])
            if so.status != "linked":
                store.append(event, [WeatherOutput(t.tweet_id, "skipped")])
                counts["skipped"] += 1
            else:
                jobs.append((event, t, so))
    total = sum(len(so.sites) for _, _, so in jobs)
    n_par = max(1, int(ctx.weather.cfg.get("parallel", 1))) if jobs else 1
    print(f"  [weather] {len(jobs)} tweets, {total} windows to fetch, {n_par} requests at once", flush=True)

    def fetch(job):
        _, t, so = job
        out = WeatherOutput(t.tweet_id, "done")
        for i, site in enumerate(so.sites):
            w = ctx.weather.window(site, norm[t.tweet_id].tweet_time_ms)
            out.windows.append(WeatherWindow(i, site.site_id, site.tier, **w))
        return out

    t0, done, next_report = time.perf_counter(), 0, PROGRESS_EVERY
    with ThreadPoolExecutor(max_workers=n_par) as pool:
        futures = {pool.submit(fetch, j): j for j in jobs}
        try:
            for f in as_completed(futures):
                event, t, so = futures[f]
                try:
                    out = f.result()
                except Exception as exc:                   # noqa: BLE001  (Earth Engine raises many kinds)
                    counts["fetch_error"] += 1
                    if counts["fetch_error"] <= MAX_ERRORS_SHOWN:
                        print(f"WARNING: weather fetch failed for tweet {t.tweet_id}, "
                              f"skipped for this run: {exc}", flush=True)
                    continue
                store.append(event, [out])
                counts["done"] += 1
                counts["windows"] += len(out.windows)
                counts["incomplete"] += sum(not w.complete for w in out.windows)
                done += len(so.sites)
                if done >= next_report:
                    next_report += PROGRESS_EVERY
                    s = time.perf_counter() - t0
                    left = (total - done) * s / done / 60
                    print(f"  [weather] {done}/{total} windows, {done / s:.2f} windows/s, "
                          f"about {left:.0f} min left", flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    if jobs:
        s = time.perf_counter() - t0
        print(f"  [weather] {done} windows in {s / 60:.1f} min ({done / max(s, 1e-9):.2f} windows/s)",
              flush=True)
    return dict(counts)
