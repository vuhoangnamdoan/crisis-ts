"""Gazetteer step (stage 2): look each Path 1 mention up in GeoNames and list its candidate rows, so the
Resolver (stage 3) only has to pick one row, and no call is made when the choice is clear.

Per mention (records.GazResult status):
1. ``event_name``: the mention names the event, not a place (thresholds ``gazetteer.event_words``, or a
   hashtag of the storm name from the event folder): dropped.
2. Role group (thresholds ``gazetteer.crisis_roles``):
   - crisis (event_site, origin, destination): rows anywhere in the event countries count; an evacuation
     destination or an aid origin may lie outside the event area.
   - non_crisis (dateline, mention_only): only rows in the event area count (inside the event box or
     within ``check.bbox_margin_km``), e.g. a reporter based where the hazard is.
3. Lookup of the mention text, which the Reader already wrote as a standard name. The Reader qualifier
   is used as the state when it names one (full name or code: "South Carolina", "SC"). If the name finds
   no row, it is tried again with abbreviations written out (thresholds ``gazetteer.abbreviations``:
   "St. Johns County" -> "Saint Johns County", as GeoNames spells it). The Reader level and the
   qualifier state are hints: if no row fits them, the lookup is tried again without the qualifier
   state, then without the level ("Lancaster" read as a county finds the town).
   For a crisis mention, rows in the event area are searched first and rows elsewhere added, so a wrong
   qualifier state cannot hide the place in the event area.
4. Candidates are ranked in-area first, then by population; the top ``gazetteer.max_candidates`` are kept.
   - no row                                           -> ``no_row``: dropped
   - all rows in one ERA5 cell, ``auto`` feature code -> ``auto``: the top row, no LLM call
   - anything else                                    -> ``pick``: the Resolver picks a row (stage 3)
"""

from __future__ import annotations

import re

from .. import levels as L
from ..geo import era5_cell
from ..records import GazetteerOutput, GazResult, ReaderOutput, RouterOutput
from ..tools.gazetteer import norm_name
from . import new_counts, pending_by_event, upstream

STAGE = "gazetteer"
STORM_HAZARDS = ("hurricane", "cyclone", "typhoon", "storm")


def storm_name(event: str) -> str | None:
    """"hurricane_florence_2018" -> "florence"; None for an event that is not a named storm."""
    parts = event.split("_")
    return parts[1] if len(parts) >= 3 and parts[0] in STORM_HAZARDS else None


def is_event_name(text: str, event: str, words: list[str]) -> bool:
    if text.startswith("#"):
        body = norm_name(text[1:]).replace(" ", "")
        return any(w in body for w in words) or body == storm_name(event)
    return any(w in norm_name(text).split() for w in words)


def expand(name: str, abbreviations: dict[str, str]) -> str:
    """Write out abbreviated words: "St. Johns County" -> "Saint Johns County" (case-insensitive, with or
    without the dot; a word followed by another word, so "Main St" is left as it is)."""
    for short, full in abbreviations.items():
        name = re.sub(rf"\b{re.escape(short)}\.?(?=\s)", full, name, flags=re.IGNORECASE)
    return name


def variants(text: str, qualifier_state: str | None, abbreviations: dict[str, str]):
    """(query, admin1) to try in order: the name, then the name with abbreviations written out, each with
    the qualifier state; then both again without the state (the qualifier is a hint)."""
    name = text.lstrip("#").strip()
    names = list(dict.fromkeys([name, expand(name, abbreviations)]))
    states = [qualifier_state, None] if qualifier_state else [None]
    return [(q, st) for st in states for q in names]


def in_area(c, margin_km: float) -> bool:
    return c.in_footprint or (c.dist_km is not None and c.dist_km <= margin_km)


def group_of(role: str, crisis_roles) -> str:
    return "crisis" if role in crisis_roles else "non_crisis"


def search(ctx, event: str, m, level: str, q_state, area_only: bool, margin: float):
    """First rows found: Reader level, then any feature code; each over the mention variants.
    Returns (rows, query, admin1, level_relaxed); rows is [] when nothing is found."""
    prof = ctx.profiles[event]
    tried = None
    for lvl in (level, None):
        for query, admin1 in variants(m.text, q_state, ctx.thresholds["gazetteer"]["abbreviations"]):
            rows, relaxed = ctx.gazetteer.lookup(query, lvl, prof["countries"], admin1, None, prof["bbox"])
            if area_only:
                rows = [c for c in rows if in_area(c, margin)]
            tried = tried or (query, admin1)
            if rows:
                return rows, query, admin1, relaxed or lvl is None
    return [], *tried, False


def decide(ctx, event: str, i: int, level: str, rd: ReaderOutput, states, codes) -> GazResult:
    m = rd.mentions[i]
    th = ctx.thresholds["gazetteer"]
    group = group_of(m.role, th["crisis_roles"])
    if is_event_name(m.text, event, th["event_words"]):
        return GazResult(i, "event_name", group, m.role, query=m.text)
    margin = float(ctx.thresholds["check"]["bbox_margin_km"])
    q = m.qualifier.strip()
    q_state = (states.get(norm_name(q)) or codes.get(q.upper())) if q else None
    rows, query, admin1, relaxed = search(ctx, event, m, level, q_state, True, margin)
    if group == "crisis":
        more, q2, a2, r2 = search(ctx, event, m, level, q_state, False, margin)
        if not rows:
            query, admin1, relaxed = q2, a2, r2
        seen = {c.id for c in rows}
        rows = rows + [c for c in more if c.id not in seen]
    out = GazResult(i, "no_row", group, m.role, query, admin1 or "", level_relaxed=relaxed)
    if not rows:
        return out
    rows.sort(key=lambda c: (not in_area(c, margin), -c.population, c.id))
    cells = {tuple(era5_cell(c.lat, c.lon)) for c in rows}
    out.n_rows, out.rows = len(rows), rows[: int(th["max_candidates"])]
    if len(cells) == 1 and L.auto_ok(rows[0].feature_code):
        out.status, out.chosen = "auto", rows[0]
    else:
        out.status = "pick"
    return out


def run(ctx, tweets) -> dict:
    counts = new_counts()
    readers = upstream(ctx, "reader", tweets)
    routers = upstream(ctx, "router", tweets)
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        countries = [c.upper() for c in ctx.profiles[event]["countries"]]
        states = {norm_name(n): n for cc in countries for n in ctx.gazetteer.admin1_names(cc)}
        codes = {k: v for cc in countries for k, v in ctx.gazetteer.admin1_codes(cc).items()}
        for t in items:
            rt: RouterOutput = routers[t.tweet_id]
            out = GazetteerOutput(t.tweet_id)
            for p in rt.path1:
                g = decide(ctx, event, p["mention_idx"], p["level"], readers[t.tweet_id], states, codes)
                out.results.append(g)
                counts[g.status] += 1
                counts[f"{g.group}_{g.status}"] += 1
                counts["level_relaxed"] += int(g.level_relaxed)
            store.append(event, [out])
            counts["tweets"] += 1
    return dict(counts)
