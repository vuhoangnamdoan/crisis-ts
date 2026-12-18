"""Path 2 (event level): one weather site per event, for tweets Path 1 could not place.

Path 1 drops a tweet that names no usable place. Path 2 gives such a tweet the weather of one place per
event: the place where the event's impact was centred, as its Wikipedia page says. This is the
automated counterpart of CrisisTS's hand-picked station per event.

Per event (one record in ``<run>/event_site/<event>.json``):
1. Wikipedia: the page text (tools/wikipedia.py). The query comes from ``event_profiles.yaml``
   (``wikipedia_title`` if set, else the event name in words); the page found is written to the record.
2. Model (stage ``event_place``): names the main impact place, copies the supporting sentence, or abstains.
   Code checks that the sentence is in the page text; the model never writes coordinates or IDs.
3. Gazetteer: the Path 1 lookup (stages/gazetteer.decide) finds the GeoNames rows of the name. If the rows
   are in one ERA5 cell the top row is taken (``event_auto``); otherwise the Path 1 Resolver prompt picks
   one row, shown the supporting sentence as its "tweet" (``event_picked``), and may answer null.
4. The row becomes a Site (tier A point or tier B outline, as in Path 1), ``group`` = "event".

Status of a record: ok | abstain | invalid | no_page | bad_quote | no_row | none | no_shape.
Only ``ok`` has a site. Nothing is guessed when a step fails: the event's tweets stay dropped.

Assembly (``build_sites`` / ``link``) runs in a second run folder (default ``main_path2``) with the same
layout as a Path 1 run, so ``stage weather`` and ``scripts/export_csv.py`` work on it unchanged.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .. import levels as L
from .. import llm
from ..geo import era5_cell
from ..records import (Drop, Link, LinkOutput, Mention, Normalized, ReaderOutput, Site, SitesOutput,
                       WeatherOutput, from_dict, to_dict)
from ..tools.gazetteer import norm_name
from . import gazetteer as G
from . import resolver as RS
from . import new_counts

STAGE = "event_place"
DIR = "event_site"


def query_for(event: str, profile: dict) -> str:
    """Wikipedia search text: ``wikipedia_title`` from the profile, else the event name in words."""
    return profile.get("wikipedia_title") or event.replace("_", " ")


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def quote_in_text(quote: str, text: str) -> bool:
    return bool(quote.strip()) and _squash(quote) in _squash(text)


def record_path(ctx, event: str) -> Path:
    return ctx.root / DIR / f"{event}.json"


def read_record(ctx, event: str) -> dict | None:
    p = record_path(ctx, event)
    return json.loads(p.read_text()) if p.exists() else None


def make_site(ctx, cand, level: str, text: str, how: str):
    """(Site, None) or (None, reason). Same tier rule and shape lookup as Path 1 sites."""
    tier = L.tier_of_code(cand.feature_code)
    site = Site(site_id=cand.id, kind="place", level=level, source="gazetteer+wikipedia", name=cand.name,
                lat=cand.lat, lon=cand.lon, tier=tier, group="event", how=how, mentions=[text],
                roles=["event_site"])
    if tier == "B":
        geom, src = (None, None)
        if ctx.boundaries is not None:
            iso3 = ctx.gazetteer.iso3.get(cand.country_code) if ctx.gazetteer is not None else None
            geom, src = ctx.boundaries.shape_for(cand, iso3)
        if geom is None:
            return None, "no_shape"
        site.shape_ref = ctx.boundaries.save(cand.id, geom, src)
    else:
        site.cell = era5_cell(cand.lat, cand.lon)
    return site, None


def decide_event(ctx, wiki, event: str) -> dict | None:
    """The record of one event, or None when the model gave no reply (retry in the next run)."""
    prof = ctx.profiles[event]
    page = wiki.lead(query_for(event, prof))
    rec = {"event": event, "status": "", "wikipedia": {k: page[k] for k in ("query", "title", "url")},
           "place": None, "model": None, "reason": "", "site": None}
    if not page["text"]:
        rec["status"] = "no_page"
        return rec
    payload = {"event_summary": ctx.event_summary(event), "text": page["text"]}
    res = ctx.llm.call(STAGE, payload, llm.render(STAGE, **payload), llm.schema(STAGE))
    if res.no_reply:
        return None
    rec["model"] = res.model
    if not res.valid:
        rec["status"] = "invalid"
        return rec
    d = res.data
    place = d["place"]
    rec["place"], rec["reason"] = place, place["reason"]
    if d["abstain"]:
        rec["status"] = "abstain"
        return rec
    if not quote_in_text(place["quote"], page["text"]):
        rec["status"] = "bad_quote"
        return rec

    rd = ReaderOutput(f"event:{event}", [Mention(place["text"], place["level"], "event_site", place["qualifier"])])
    countries = [c.upper() for c in prof["countries"]]
    states = {norm_name(n): n for cc in countries for n in ctx.gazetteer.admin1_names(cc)}
    codes = {k: v for cc in countries for k, v in ctx.gazetteer.admin1_codes(cc).items()}
    g = G.decide(ctx, event, 0, place["level"], rd, states, codes)
    if g.status == "no_row":
        rec["status"] = "no_row"
        return rec
    how, chosen = "event_auto", g.chosen
    if g.status == "pick":
        out = RS.resolve_tweet(ctx, event, rd, [g], place["quote"])
        if out is None:
            return None
        pk = out.picks[0]
        if pk.chosen is None:
            rec["status"], rec["reason"] = ("none" if pk.status == "none" else "invalid"), pk.reason
            return rec
        how, chosen = "event_picked", pk.chosen
    site, why = make_site(ctx, chosen, place["level"], place["text"], how)
    if site is None:
        rec["status"] = why
        return rec
    rec["status"], rec["site"] = "ok", to_dict(site)
    return rec


def run(ctx, wiki, events: list[str]) -> dict:
    """Decide the sites of ``events`` that have no record yet; records are written one file per event."""
    counts = new_counts()
    for event in events:
        if read_record(ctx, event) is not None:
            counts["cached"] += 1
            continue
        rec = decide_event(ctx, wiki, event)
        if rec is None:
            counts["no_reply"] += 1
            continue
        p = record_path(ctx, event)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
        counts[rec["status"]] += 1
    return dict(counts)


# ---- assembly: Path 1 drops -> event site -> weather -> link ----------------------------------------
TARGET_REASONS = {"no_path1_mention"}


def target_tweets(main_ctx, tweets, include_no_site: bool = False):
    """Tweets Path 1 dropped for want of a place: sites status dropped with reason ``no_path1_mention``
    (and ``no_site`` if asked)."""
    reasons = TARGET_REASONS | ({"no_site"} if include_no_site else set())
    raw = main_ctx.store("sites").read_all(sorted({t.event for t in tweets}))
    out = []
    for t in tweets:
        r = raw.get(t.tweet_id)
        if r and r["status"] == "dropped" and (r.get("tweet_reason") or "no_site") in reasons:
            out.append(t)
    return out


def build_sites(main_ctx, ctx, tweets) -> dict:
    """Write ``normalize`` and ``sites`` of the Path 2 run: each tweet gets its event's site, if it has one."""
    counts = new_counts()
    norm = main_ctx.store("normalize").read_all(sorted({t.event for t in tweets}))
    n_store, s_store = ctx.store("normalize"), ctx.store("sites")
    for event in sorted({t.event for t in tweets}):
        rec = read_record(ctx, event)
        site = from_dict(Site, rec["site"]) if rec and rec["status"] == "ok" else None
        have_norm = n_store.done_ids(event)
        for t in [x for x in s_store.pending(tweets) if x.event == event]:
            if t.tweet_id not in have_norm:
                n_store.append(event, [from_dict(Normalized, norm[t.tweet_id])])
            if site is None:
                reason = rec["status"] if rec else "no_event_site"
                out = SitesOutput(t.tweet_id, "dropped", tweet_reason=f"event_site_{reason}")
            else:
                out = SitesOutput(t.tweet_id, "linked", [site])
            s_store.append(event, [out])
            counts[out.status] += 1
            if out.tweet_reason:
                counts[out.tweet_reason] += 1
    return dict(counts)


def link(ctx, tweets) -> dict:
    """Link rows of the Path 2 run, in the Path 1 format: one row per (tweet, site) with a complete window."""
    counts = new_counts()
    events = sorted({t.event for t in tweets})
    norm = ctx.store("normalize").read_all(events)
    raw_sites = ctx.store("sites").read_all(events)
    raw_weather = ctx.store("weather").read_all(events)
    store = ctx.store("link")
    for event in events:
        rec = read_record(ctx, event)
        model = (rec or {}).get("model")
        for t in store.pending([x for x in tweets if x.event == event]):
            so = from_dict(SitesOutput, raw_sites[t.tweet_id])
            wo = from_dict(WeatherOutput, raw_weather[t.tweet_id])
            links = []
            if so.status == "linked":
                for i, w in enumerate(wo.windows):
                    if not w.complete:
                        counts["weather_missing"] += 1
                        continue
                    site = so.sites[i]
                    why = f"event_fallback; wikipedia '{rec['wikipedia']['title']}'; {rec['reason']}"
                    links.append(Link(t.tweet_id, i, event, from_dict(Normalized, norm[t.tweet_id]).tweet_time_ms,
                                      site, {STAGE: model}, why, w.start_ms, w.end_ms))
            if links:
                out = LinkOutput(t.tweet_id, "linked", links)
            else:
                code = so.tweet_reason or "weather_missing"
                out = LinkOutput(t.tweet_id, "dropped",
                                 drop=Drop(t.tweet_id, event, "sites" if so.status != "linked" else "weather", code))
            store.append(event, [out])
            counts[out.status] += 1
            counts["links"] += len(out.links)
    return dict(counts)
