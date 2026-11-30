"""Link stage: final rows, one per (tweet, site) with a complete weather window.

Each row carries the site (with its role group and the Reader roles of the mentions it covers), its window
bounds, the models used, and a short reason (how the row was chosen: by the gazetteer step or by the
Resolver, with the Resolver's reason). Per tweet the status is:
  linked          at least one site with a complete window
  dropped         with a Drop record naming the stage and reason code
Whether a tweet with several sites becomes one sample per site or one sample with several windows is
decided when the dataset is assembled, not here.
"""

from __future__ import annotations

from ..records import Drop, Link, LinkOutput, SitesOutput, WeatherOutput, from_dict
from . import new_counts, pending_by_event, upstream

STAGE = "link"


def _reason(site, pk) -> str:
    parts = [f"{site.group}", f"{pk.status if pk else '?'}"]
    if pk is not None and pk.status == "picked" and pk.reason:
        parts.append(f'resolver "{pk.reason}"')
    if len(site.mentions) > 1:
        parts.append("covers " + ", ".join(site.mentions))
    return "; ".join(parts)


def run(ctx, tweets) -> dict:
    counts = new_counts()
    events = sorted({t.event for t in tweets})
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    resolved = upstream(ctx, "resolver", tweets)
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
                pk_of = {p.mention_idx: p for p in rs.picks}
                links = []
                win = {w.site_idx: w for w in wo.windows}
                for i, site in enumerate(so.sites):
                    w = win.get(i)
                    if w is None or not w.complete:
                        counts["weather_missing"] += 1
                        continue
                    pk = pk_of.get(site.mention_idxs[0]) if site.mention_idxs else None
                    models = {"reader": rd.model}
                    if rs.model:                        # no Resolver call when the gazetteer step settled all
                        models["resolver"] = rs.model
                    links.append(Link(t.tweet_id, i, event, norm[t.tweet_id].tweet_time_ms, site, models,
                                      _reason(site, pk), w.start_ms, w.end_ms))
                if links:
                    out = LinkOutput(t.tweet_id, "linked", links)
                else:
                    out = LinkOutput(t.tweet_id, "dropped",
                                     drop=Drop(t.tweet_id, event, "weather", "weather_missing"))
            store.append(event, [out])
            counts[out.status] += 1
            counts["links"] += len(out.links)
    return dict(counts)
