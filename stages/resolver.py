"""Resolver: one LLM call per tweet. For each Path 1 mention it keeps or drops the place and, for a kept
one, fills the fields the gazetteer lookup filters on (name, admin1, admin2, country) plus the basis,
a quote and a reason.

The model gives no drop label; its ``reason`` says why it kept or dropped a place. Code sets
``drop_reason`` = ``by_model`` for a model drop, or the name of the check that failed:
- one answer per mention to resolve (``missing_answer`` otherwise; extra or repeated idx are ignored);
- a kept answer needs a name and a basis (``kept_without_fields``: the model said keep but left them
  empty) and a quote found in the tweet (``quote_not_found``);
- admin1 must be a division of the chosen country, or "" (``admin1_country_mismatch``).
The schema fixes ``idx``, ``admin1`` and ``country`` to enums built for the tweet and the event.
"""

from __future__ import annotations

import re

from .. import llm
from ..records import BASES, ReaderOutput, Resolution, ResolverOutput
from . import in_parallel, new_counts, pending_by_event, upstream

STAGE = "resolver"
_WS = re.compile(r"\s+")


def _squash(s: str) -> str:
    return _WS.sub(" ", s).strip().lower()


def quote_in(quote: str, text: str) -> bool:
    q = _squash(quote)
    return bool(q) and q in _squash(text)


def mention_table(rd: ReaderOutput) -> str:
    return "\n".join(f"{i} | {m.text} | {m.level} | {m.role} | {m.qualifier or '-'}"
                     for i, m in enumerate(rd.mentions))


def admin1_by_country(gazetteer, countries: list[str]) -> dict[str, list[str]]:
    return {cc: gazetteer.admin1_names(cc) for cc in countries}


def admin1_list(gazetteer, divisions: dict[str, list[str]]) -> str:
    lines = []
    for cc, names in divisions.items():
        label = gazetteer.country_names.get(cc, cc)
        lines.append(f"{cc} ({label}): {'; '.join(names) if names else 'none'}")
    return "\n".join(lines)


def build_schema(resolve_idx: list[int], divisions: dict[str, list[str]]) -> dict:
    sch = llm.schema(STAGE)
    arr = sch["properties"]["places"]
    arr["minItems"] = arr["maxItems"] = len(resolve_idx)
    item = arr["items"]["properties"]
    item["idx"] = {"enum": list(resolve_idx)}
    item["admin1"] = {"enum": sorted({n for names in divisions.values() for n in names}) + [""]}
    item["country"] = {"enum": list(divisions)}
    return sch


def parse(data: dict | None, resolve_idx: list[int], clean: str,
          divisions: dict[str, list[str]]) -> list[Resolution]:
    if data is None:
        return [Resolution(i, False, "invalid_output") for i in resolve_idx]
    first = {}
    for a in data.get("places", []):
        first.setdefault(a.get("idx"), a)
    out = []
    for i in resolve_idx:
        a = first.get(i)
        if a is None:
            out.append(Resolution(i, False, "missing_answer"))
            continue
        r = Resolution(i, bool(a["keep"]), "none", a["name"].strip(), a["admin1"], a["admin2"].strip(),
                       a["country"], a["basis"], a["quote"].strip(), a["reason"])
        if r.keep:
            if r.basis not in BASES or not r.name:
                r.keep, r.drop_reason = False, "kept_without_fields"
            elif not quote_in(r.quote, clean):
                r.keep, r.drop_reason = False, "quote_not_found"
            elif r.admin1 and r.admin1 not in divisions.get(r.country, []):
                r.keep, r.drop_reason = False, "admin1_country_mismatch"
        else:
            r.drop_reason = "by_model"              # why: see r.reason
        out.append(r)
    return out


def resolve_tweet(ctx, event: str, rd: ReaderOutput, resolve_idx: list[int], clean: str) -> ResolverOutput | None:
    """None when vLLM gave no reply (the tweet is not written, so the next run sends it again)."""
    countries = [c.upper() for c in ctx.profiles[event]["countries"]]
    divisions = admin1_by_country(ctx.gazetteer, countries)
    payload = {"tweet": clean, "event_summary": ctx.event_summary(event), "mention_table": mention_table(rd),
               "resolve_idx": ", ".join(map(str, resolve_idx)), "admin1_list": admin1_list(ctx.gazetteer, divisions)}
    res = ctx.llm.call(STAGE, payload, llm.render(STAGE, **payload), build_schema(resolve_idx, divisions))
    if res.no_reply:
        return None
    return ResolverOutput(rd.tweet_id, parse(res.data if res.valid else None, resolve_idx, clean, divisions),
                          res.valid, res.model, res.cached)


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    routers = upstream(ctx, "router", tweets)
    store = ctx.store(STAGE)
    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        todo = []
        for t in items:
            rt = routers[t.tweet_id]
            idx = [p["mention_idx"] for p in rt.path1]
            if rt.tweet_reason or not idx:
                store.append(event, [ResolverOutput(t.tweet_id)])
                counts["no_call"] += 1
            else:
                todo.append((t, idx))

        def resolve(item):
            t, idx = item
            return resolve_tweet(ctx, event, readers[t.tweet_id], idx, norm[t.tweet_id].clean_text)

        for (t, _idx), out in in_parallel(ctx, todo, resolve):
            if out is None:
                counts["no_reply"] += 1
                continue
            store.append(event, [out])
            counts["calls"] += 1
            counts["invalid_output"] += int(not out.valid)
            for r in out.resolutions:
                counts[f"basis_{r.basis}" if r.keep else f"drop_{r.drop_reason}"] += 1
    return dict(counts)
