"""Link stage: final rows, one per (tweet, site) with a complete weather window.

Each row carries the site, its window bounds, the models and prompt versions used, and a short reason
(the Resolver's basis and quote, and how the lookup chose the row). Per tweet the status is:
  linked          at least one site with a complete window
  dropped         with a Drop record naming the stage and reason code
Whether a tweet with several sites becomes one sample per site or one sample with several windows is
decided when the dataset is assembled, not here.
"""

from __future__ import annotations

from ..records import Drop, Link, LinkOutput, SitesOutput, WeatherOutput, from_dict
from . import new_counts, pending_by_event, upstream

STAGE = "link"


def _reason(site, lk) -> str:
    parts = [f"basis {site.basis}", f"lookup {lk.status if lk else '?'}"]
    if site.quote:
        parts.append(f'quote "{site.quote}"')
    if len(site.mentions) > 1:
        parts.append("covers " + ", ".join(site.mentions))
    return "; ".join(parts)


def run(ctx, tweets) -> dict:
    counts = new_counts()
    events = sorted({t.event for t in tweets})
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    resolved = upstream(ctx, "resolver", tweets)
    lookups = upstream(ctx, "lookup", tweets)
    raw_sites = ctx.store("sites").read_all(events)
    raw_weather = ctx.store("weather").read_all(events)
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        for t in items:
            so = from_dict(SitesOutput, raw_sites[t.tweet_id])
            wo = from_dict(WeatherOutput, raw_weather[t.tweet_id])
            if so.status == "dropped":
                code = so.tweet_reason or (so.reasons[0]["code"] if so.reasons else "no_site")
                out = LinkOutput(t.tweet_id, "dropped", drop=Drop(t.tweet_id, event, "sites", code))
            else:
                rd, rs = readers[t.tweet_id], resolved[t.tweet_id]
                lk_of = {r.mention_idx: r for r in lookups[t.tweet_id].results}
                links = []
                win = {w.site_idx: w for w in wo.windows}
                for i, site in enumerate(so.sites):
                    w = win.get(i)
                    if w is None or not w.complete:
                        counts["weather_missing"] += 1
                        continue
                    lk = lk_of.get(site.mention_idxs[0]) if site.mention_idxs else None
                    models = {"reader": rd.model, "resolver": rs.model}
                    if lk is not None and lk.model:
                        models["resolver_tie"] = lk.model
                    links.append(Link(t.tweet_id, i, event, norm[t.tweet_id].tweet_time_ms, site, models,
                                      _reason(site, lk), w.start_ms, w.end_ms))
                if links:
                    out = LinkOutput(t.tweet_id, "linked", links)
                else:
                    out = LinkOutput(t.tweet_id, "dropped",
                                     drop=Drop(t.tweet_id, event, "weather", "weather_missing"))
            store.append(event, [out])
            counts[out.status] += 1
            counts["links"] += len(out.links)
    return dict(counts)
