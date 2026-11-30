"""Resolver (stage 3): pick one gazetteer row per mention, from the candidates the gazetteer step (stage 2)
listed. One LLM call per tweet, only for the mentions marked ``pick``, with no thinking. The Resolver does
not decide whether a place is kept (the role group did that in stage 2); it only says which real place
the tweet means, or null when no candidate fits.

Mentions the gazetteer step settled get a Pick written by code (no call): ``auto`` with its row, or
``event_name`` / ``no_row`` as drops. A tweet with nothing to pick makes no call.

Per picked mention (records.Pick status): ``picked`` (a row from its own list), ``none`` (null),
``missing_answer`` (no answer for that idx), ``invalid`` (the output failed the schema twice, or the id
is not in that mention's list). The schema fixes ``idx`` to the mentions to pick and ``chosen_id`` to the
shown ids plus null; code checks each id against its own mention's list.
"""

from __future__ import annotations

from .. import llm
from ..records import Candidate, GazetteerOutput, GazResult, Pick, ReaderOutput, ResolverOutput
from . import in_parallel, new_counts, pending_by_event, upstream

STAGE = "resolver"


def candidate_row(c: Candidate, margin_km: float) -> str:
    chain = " > ".join(x for x in c.admin_chain if x)
    near = c.in_footprint or (c.dist_km is not None and c.dist_km <= margin_km)
    km = "?" if c.dist_km is None else f"{c.dist_km:g}"
    return f"{c.id} | {c.name} | {c.feature_code} | {chain} | {c.population} | {'yes' if near else 'no'} | {km}"


def mention_table(rd: ReaderOutput) -> str:
    return "\n".join(f"{i} | {m.text} | {m.level} | {m.role} | {m.qualifier or '-'}"
                     for i, m in enumerate(rd.mentions))


def candidate_tables(rd: ReaderOutput, todo: list[GazResult], margin_km: float) -> str:
    blocks = []
    for g in todo:
        m = rd.mentions[g.mention_idx]
        rows = "\n".join(candidate_row(c, margin_km) for c in g.rows)
        blocks.append(f'idx {g.mention_idx}: "{m.text}" ({m.level}, {m.role})\n{rows}')
    return "\n\n".join(blocks)


def build_schema(todo: list[GazResult]) -> dict:
    sch = llm.schema(STAGE)
    arr = sch["properties"]["picks"]
    arr["minItems"] = arr["maxItems"] = len(todo)
    item = arr["items"]["properties"]
    item["idx"] = {"enum": [g.mention_idx for g in todo]}
    item["chosen_id"] = {"enum": sorted({c.id for g in todo for c in g.rows}) + [None]}
    return sch


def parse(data: dict | None, todo: list[GazResult]) -> list[Pick]:
    if data is None:
        return [Pick(g.mention_idx, "invalid", g.group, g.role, n_rows=g.n_rows) for g in todo]
    first = {}
    for a in data.get("picks", []):
        first.setdefault(a.get("idx"), a)                   # repeated or extra idx are ignored
    out = []
    for g in todo:
        p = Pick(g.mention_idx, "missing_answer", g.group, g.role, n_rows=g.n_rows)
        a = first.get(g.mention_idx)
        if a is not None:
            p.reason = a.get("reason", "")
            cid = a.get("chosen_id")
            rows = {c.id: c for c in g.rows}
            if cid is None:
                p.status = "none"
            elif cid in rows:
                p.status, p.chosen = "picked", rows[cid]
            else:
                p.status, p.reason = "invalid", f"id {cid} not in this mention's list; {p.reason}"
        out.append(p)
    return out


def from_gazetteer(g: GazResult) -> Pick:
    """The Pick code writes for a mention the gazetteer step settled (auto) or dropped."""
    reason = "gazetteer: one ERA5 cell" if g.status == "auto" else f"gazetteer: {g.status}"
    return Pick(g.mention_idx, g.status, g.group, g.role, g.chosen, g.n_rows, reason)


def resolve_tweet(ctx, event: str, rd: ReaderOutput, todo: list[GazResult], clean: str) -> ResolverOutput | None:
    """None when vLLM gave no reply (the tweet is not written, so the next run sends it again)."""
    margin = float(ctx.thresholds["check"]["bbox_margin_km"])
    payload = {"tweet": clean, "event_summary": ctx.event_summary(event), "mention_table": mention_table(rd),
               "candidate_tables": candidate_tables(rd, todo, margin)}
    res = ctx.llm.call(STAGE, payload, llm.render(STAGE, **payload), build_schema(todo))
    if res.no_reply:
        return None
    return ResolverOutput(rd.tweet_id, parse(res.data if res.valid else None, todo), res.valid, res.model,
                          res.cached)


def run(ctx, tweets) -> dict:
    counts = new_counts()
    norm = upstream(ctx, "normalize", tweets)
    readers = upstream(ctx, "reader", tweets)
    gaz = upstream(ctx, "gazetteer", tweets)
    store = ctx.store(STAGE)

    def with_gazetteer(t, out: ResolverOutput | None) -> ResolverOutput:
        """Add the code-written Picks of the mentions the gazetteer step settled, in mention order."""
        out = out or ResolverOutput(t.tweet_id)
        g: GazetteerOutput = gaz[t.tweet_id]
        out.picks += [from_gazetteer(x) for x in g.results if x.status != "pick"]
        out.picks.sort(key=lambda p: p.mention_idx)
        return out

    def count(out):
        for p in out.picks:
            counts[p.status] += 1
            counts[f"{p.group}_{p.status}"] += 1

    for event, items in pending_by_event(ctx, STAGE, tweets).items():
        todo = []
        for t in items:
            picks = [x for x in gaz[t.tweet_id].results if x.status == "pick"]
            if picks:
                todo.append((t, picks))
            else:
                out = with_gazetteer(t, None)
                store.append(event, [out])
                counts["no_call"] += 1
                count(out)

        def resolve(item):
            t, picks = item
            return resolve_tweet(ctx, event, readers[t.tweet_id], picks, norm[t.tweet_id].clean_text)

        for (t, _picks), out in in_parallel(ctx, todo, resolve):
            if out is None:
                counts["no_reply"] += 1
                continue
            counts["calls"] += 1
            counts["invalid_output"] += int(not out.valid)
            out = with_gazetteer(t, out)
            store.append(event, [out])
            count(out)
    return dict(counts)
