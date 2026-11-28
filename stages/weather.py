"""Weather stage: one hourly ERA5 window per linked site.

Only tweets whose sites status is ``linked`` get windows; others are written as ``skipped`` so the
stage stays complete for every tweet. A window with any missing hour is kept with ``complete=False``;
the link stage drops it.
"""

from __future__ import annotations

from ..records import SitesOutput, WeatherOutput, WeatherWindow, from_dict
from . import new_counts, pending_by_event, upstream

STAGE = "weather"


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    raw_sites = ctx.store("sites").read_all(sorted({t.event for t in tweets}))
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        for t in items:
            so = from_dict(SitesOutput, raw_sites[t.tweet_id])
            if so.status != "linked":
                store.append(event, [WeatherOutput(t.tweet_id, "skipped")])
                counts["skipped"] += 1
                continue
            out = WeatherOutput(t.tweet_id, "done")
            for i, site in enumerate(so.sites):
                w = ctx.weather.window(site, norm[t.tweet_id].tweet_time_ms)
                out.windows.append(WeatherWindow(i, site.site_id, site.tier, **w))
                counts["windows"] += 1
                counts["incomplete"] += int(not w["complete"])
            store.append(event, [out])
            counts["done"] += 1
    return dict(counts)
