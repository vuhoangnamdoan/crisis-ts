"""Run Path 2 (event-level fallback), after Path 1 has run to stage 6 in outputs/runs/main/.

    python scripts/run_path2.py --step 1     # one site per event: Wikipedia + model + gazetteer (vLLM)
    python scripts/run_path2.py --step 2     # drops of Path 1 -> event site -> ERA5 weather -> link (Earth Engine)
    python scripts/export_csv.py --run main main_path2     # Path 1 + Path 2 rows in one CSV

Step 1 writes outputs/runs/main_path2/event_site/<event>.json: the Wikipedia page used, the place the model
named with its supporting sentence, the GeoNames row, and a status. CHECK THESE FILES BY HAND before step 2:
a wrong event site puts the wrong weather on every tweet of that event.
Step 2 gives every tweet Path 1 dropped with reason no_path1_mention (add --include-no-site for no_site too)
the weather of its event's site. Rows are marked group=event, how=event_auto|event_picked in the CSV.

Both steps resume: events with a record and tweets already written are skipped.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # so "import geoalign" works

from geoalign import pipeline                                       # noqa: E402
from geoalign.cache import Cache                                    # noqa: E402
from geoalign.llm import LLM                                        # noqa: E402
from geoalign.stages import event_site as ES                        # noqa: E402
from geoalign.store import included_events, load_tweets, require_profile_fields, run_root   # noqa: E402

SOURCE_RUN, RUN = "main", "main_path2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True, choices=[1, 2], help="1 event sites, 2 weather + link")
    ap.add_argument("--include-no-site", action="store_true",
                    help="step 2: also give the event site to tweets Path 1 dropped as no_site")
    ap.add_argument("--limit", type=int, help="step 2: first N target tweets of each event (smoke test)")
    args = ap.parse_args()

    out_dir = run_root(RUN)
    pipeline.log_to(out_dir / "run.log")
    events = included_events()
    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}  path2 step={args.step}  events={len(events)}")
    cache = Cache()
    ctx = pipeline.Context(run=RUN, cache=cache)

    if args.step == 1:
        require_profile_fields(events, ["countries", "start", "end", "bbox"], ctx.profiles)
        from geoalign.tools.boundaries import Boundaries
        from geoalign.tools.gazetteer import Gazetteer
        from geoalign.tools.nominatim import Nominatim
        from geoalign.tools.wikipedia import Wikipedia
        todo = [e for e in events if ES.read_record(ctx, e) is None]
        if todo:
            llm = ctx.llm = LLM(cache)
            llm.health_check(sorted({llm.model_for("event_place"), llm.model_for("resolver")}))
        ctx.gazetteer = Gazetteer(cache=cache)
        ctx.boundaries = Boundaries(nominatim=Nominatim(cache))
        counts = ES.run(ctx, Wikipedia(cache), events)
        print(f"[event_site] {json.dumps(counts, sort_keys=True)}")
        print(f"\n{'event':<30}{'status':<10}{'place':<28}site (GeoNames id, name, tier)  | wikipedia page")
        for e in events:
            r = ES.read_record(ctx, e)
            if r is None:
                print(f"{e:<30}{'(no reply)':<10}")
                continue
            s = r["site"]
            place = (r["place"] or {}).get("text", "")
            site = f"{s['site_id']} {s['name']} {s['tier']}" if s else ""
            print(f"{e:<30}{r['status']:<10}{place:<28}{site}  | {r['wikipedia']['title']}")
        if ctx.llm is not None:
            print("\nLLM calls (stage, model, calls, invalid rate, mean s):")
            for r in cache.llm_stats():
                print(f"  {r['stage']:<13} {r['model']:<24} {r['calls']:>6} {r['invalid_rate']:>7.1%} "
                      f"{r['mean_seconds'] or 0:>7.2f}")
    else:
        main_ctx = pipeline.Context(run=SOURCE_RUN, cache=cache)
        all_tweets = [t for e in events for t in load_tweets([e])]
        tweets = ES.target_tweets(main_ctx, all_tweets, args.include_no_site)
        if args.limit:
            keep, seen = [], {}
            for t in tweets:
                seen[t.event] = seen.get(t.event, 0) + 1
                if seen[t.event] <= args.limit:
                    keep.append(t)
            tweets = keep
        print(f"target tweets: {len(tweets)} of {len(all_tweets)}")
        missing = [e for e in sorted({t.event for t in tweets}) if ES.read_record(ctx, e) is None]
        if missing:
            sys.exit(f"no event site record for {missing}: run --step 1 first")
        from geoalign.tools.boundaries import Boundaries
        from geoalign.tools.gazetteer import Gazetteer
        from geoalign.tools.nominatim import Nominatim
        from geoalign.tools.weather import ERA5
        ctx.gazetteer = Gazetteer(cache=cache)
        ctx.boundaries = Boundaries(nominatim=Nominatim(cache))
        ctx.weather = ERA5(cache=cache)
        print(f"[sites]   {json.dumps(ES.build_sites(main_ctx, ctx, tweets), sort_keys=True)}")
        print(f"[weather] {json.dumps(pipeline.run_stage(ctx, 'weather', tweets), sort_keys=True)}")
        print(f"[link]    {json.dumps(ES.link(ctx, tweets), sort_keys=True)}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
