"""Path 1 sites: chosen rows (stage 3) -> Site records -> event-area check -> merge by ERA5 cell.

The tier comes from the chosen GeoNames row: county, district and island rows are tier B (weather over
an outline), every other row tier A (weather at a point). Tier B sites need a real shape; without one the site is dropped
(``no_shape``), never replaced by a centroid. Two mentions resolving to the same place give one site.
The event-area check (inside the event box or within ``check.bbox_margin_km``) applies to non_crisis
sites only: a crisis site (event_site, origin, destination) is kept wherever it is. After the check, point sites (tier A) in the same ERA5 cell become one site that lists every mention
(``merged_same_cell``). Status per tweet: ``linked``, or ``dropped`` with the reason.
"""

from __future__ import annotations

from .. import levels as L
from ..geo import bbox_distance_km, era5_cell
from ..records import Site, SitesOutput
from . import new_counts, pending_by_event, upstream

STAGE = "sites"


def build_sites(ctx, router, resolver, readers) -> tuple[list[Site], list[dict]]:
    level_of = {p["mention_idx"]: p["level"] for p in router.path1}
    sites, reasons, by_id = [], [], {}
    for pk in resolver.picks:
        i = pk.mention_idx
        if pk.chosen is None:
            code = f"gazetteer_{pk.status}" if pk.status in ("event_name", "no_row") else f"resolver_{pk.status}"
            reasons.append({"mention_idx": i, "code": code})
            continue
        c = pk.chosen
        text = readers.mentions[i].text
        if c.id in by_id:
            add_mention(by_id[c.id], i, text, pk.role, pk.group)
            continue
        tier = L.tier_of_code(c.feature_code)
        site = Site(site_id=c.id, kind="place", level=level_of[i], source="gazetteer",
                    name=c.name, lat=c.lat, lon=c.lon, tier=tier, group=pk.group, how=pk.status,
                    mention_idxs=[i], mentions=[text], roles=[pk.role])
        if tier == "B":
            geom, src = (None, None)
            if ctx.boundaries is not None:
                iso3 = ctx.gazetteer.iso3.get(c.country_code) if ctx.gazetteer is not None else None
                geom, src = ctx.boundaries.shape_for(c, iso3)
            if geom is None:
                reasons.append({"mention_idx": i, "code": "no_shape"})
                continue
            site.shape_ref = ctx.boundaries.save(c.id, geom, src)
        else:
            site.cell = era5_cell(c.lat, c.lon)
        by_id[c.id] = site
        sites.append(site)
    return sites, reasons


def add_mention(site: Site, i: int, text: str, role: str, group: str) -> None:
    site.mention_idxs.append(i)
    site.mentions.append(text)
    site.roles.append(role)
    if group == "crisis":
        site.group = "crisis"


def check_box(sites: list[Site], bbox: list | None, margin_km: float) -> tuple[list[Site], list[dict]]:
    """Keep crisis sites, and non_crisis sites whose point lies inside the event box or within ``margin_km``."""
    kept, reasons = [], []
    for s in sites:
        _inside, dist = bbox_distance_km(s.lon, s.lat, bbox)
        if s.group == "crisis" or (dist is not None and dist <= margin_km):
            kept.append(s)
        else:
            detail = "no bbox" if dist is None else f"{dist:.1f} km from the event box"
            reasons += [{"mention_idx": i, "code": "outside_box", "detail": detail} for i in s.mention_idxs]
    return kept, reasons


def merge_cells(sites: list[Site]) -> tuple[list[Site], list[dict]]:
    """One point site per ERA5 cell; the first one in tweet order keeps the others' mentions."""
    out, reasons, first = [], [], {}
    for s in sites:
        key = tuple(s.cell) if s.cell is not None else None
        if key is not None and key in first:
            keep = first[key]
            for i, text, role in zip(s.mention_idxs, s.mentions, s.roles):
                add_mention(keep, i, text, role, s.group)
            reasons += [{"mention_idx": i, "code": "merged_same_cell", "into": keep.site_id} for i in s.mention_idxs]
            continue
        if key is not None:
            first[key] = s
        out.append(s)
    return out, reasons


def run(ctx, tweets) -> dict:
    counts = new_counts()
    readers = upstream(ctx, "reader", tweets)
    routers = upstream(ctx, "router", tweets)
    resolved = upstream(ctx, "resolver", tweets)
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        prof = ctx.profiles[event]
        for t in items:
            rt = routers[t.tweet_id]
            if rt.tweet_reason:
                out = SitesOutput(t.tweet_id, "dropped", tweet_reason=rt.tweet_reason)
            elif not rt.path1:
                out = SitesOutput(t.tweet_id, "dropped", tweet_reason="no_path1_mention")
            else:
                sites, reasons = build_sites(ctx, rt, resolved[t.tweet_id], readers[t.tweet_id])
                inside, outside = check_box(sites, prof["bbox"], float(ctx.thresholds["check"]["bbox_margin_km"]))
                kept, merged = merge_cells(inside)
                reasons += outside + merged
                out = SitesOutput(t.tweet_id, "linked" if kept else "dropped", kept, reasons,
                                  None if kept else "no_site")
            store.append(event, [out])
            counts[out.status] += 1
            counts["sites"] += len(out.sites)
            for site in out.sites:
                counts[f"sites_{site.group}"] += 1
            if out.tweet_reason:
                counts[out.tweet_reason] += 1
            for r in out.reasons:
                counts[r["code"]] += 1
    return dict(counts)
