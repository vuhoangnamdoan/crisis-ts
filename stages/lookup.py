"""Lookup + tie pass: each kept Resolver answer -> one gazetteer row, or a drop.

- 0 rows                     -> ``no_match``
- 1 row                      -> ``single``
- 2+ rows in one ERA5 cell   -> ``same_cell``: the most populous row (the weather is the same), no call
- 2+ rows in several cells   -> the tie Resolver chooses one row from at most ``lookup.max_rows`` rows:
                                ``tie_llm``, or ``tie_abstain`` (null), or ``tie_invalid``
The schema's ``chosen_id`` enum is the shown row IDs plus null, and code checks the ID again.
"""

from __future__ import annotations

from .. import llm
from ..geo import era5_cell
from ..records import Candidate, LookupOutput, LookupResult, Resolution
from . import new_counts, pending_by_event, upstream

STAGE = "lookup"
TIE_STAGE = "resolver_tie"


def candidate_row(c: Candidate) -> str:
    chain = " > ".join(x for x in c.admin_chain if x)
    km = "?" if c.dist_km is None else f"{c.dist_km:g}"
    return f"{c.id} | {c.name} | {c.feature_code} | {chain} | {c.population} | {'yes' if c.in_footprint else 'no'} | {km}"


def tie_call(ctx, event: str, r: Resolution, mention: str, level: str, rows: list[Candidate],
             clean: str) -> LookupResult:
    shown = rows[: int(ctx.thresholds["lookup"]["max_rows"])]
    ids = [c.id for c in shown]
    reading = ", ".join(x for x in (r.name, r.admin2, r.admin1, r.country) if x)
    payload = {"tweet": clean, "event_summary": ctx.event_summary(event), "mention": mention, "level": level,
               "reading": reading, "basis": r.basis, "reason": r.reason or "none",
               "candidate_table": "\n".join(candidate_row(c) for c in shown)}
    sch = llm.schema(TIE_STAGE)
    sch["properties"]["chosen_id"] = {"enum": ids + [None]}
    res = ctx.llm.call(TIE_STAGE, payload, llm.render(TIE_STAGE, **payload), sch)
    if res.no_reply:
        return LookupResult(r.mention_idx, "no_reply", len(rows))
    out = LookupResult(r.mention_idx, "tie_invalid", len(rows), rows=rows, model=res.model, cached=res.cached)
    if not res.valid or (res.data["chosen_id"] is not None and res.data["chosen_id"] not in ids):
        out.tie_reason = res.error or "id not in table"
        return out
    out.tie_reason = res.data.get("reason", "")
    chosen = res.data["chosen_id"]
    if chosen is None:
        out.status = "tie_abstain"
    else:
        out.status, out.chosen = "tie_llm", next(c for c in shown if c.id == chosen)
    return out


def lookup_one(ctx, event: str, r: Resolution, mention: str, level: str, clean: str) -> LookupResult:
    if not r.keep:
        return LookupResult(r.mention_idx, "not_kept")
    prof = ctx.profiles[event]
    rows, relaxed = ctx.gazetteer.lookup(r.name, level, [r.country], r.admin1 or None, r.admin2 or None,
                                         prof["bbox"])
    if not rows:
        return LookupResult(r.mention_idx, "no_match", 0, level_relaxed=relaxed)
    if len(rows) == 1:
        return LookupResult(r.mention_idx, "single", 1, rows[0], level_relaxed=relaxed)
    if len({tuple(era5_cell(c.lat, c.lon)) for c in rows}) == 1:
        return LookupResult(r.mention_idx, "same_cell", len(rows), rows[0], rows, relaxed)
    out = tie_call(ctx, event, r, mention, level, rows, clean)
    out.level_relaxed = relaxed
    return out


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    routers = upstream(ctx, "router", tweets)
    resolved = upstream(ctx, "resolver", tweets)
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        for t in items:
            level_of = {p["mention_idx"]: p["level"] for p in routers[t.tweet_id].path1}
            rd, out = readers[t.tweet_id], LookupOutput(t.tweet_id)
            for r in resolved[t.tweet_id].resolutions:
                res = lookup_one(ctx, event, r, rd.mentions[r.mention_idx].text, level_of[r.mention_idx],
                                 norm[t.tweet_id].clean_text)
                out.results.append(res)
                counts[res.status] += 1
                counts["level_relaxed"] += int(res.level_relaxed)
            if any(x.status == "no_reply" for x in out.results):
                continue                                # not written: the next run tries this tweet again
            store.append(event, [out])
    return dict(counts)
