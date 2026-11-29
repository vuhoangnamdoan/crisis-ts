"""Weather + link from saved sites: no LLM, no vLLM, no argument.

    python geoalign/scripts/run.py --until sites      # first: everything up to sites (needs vLLM)
    python geoalign/scripts/weather.py                # later: ERA5 windows from Earth Engine, then link

Reads geoalign/outputs/runs/main/sites/<event>.jsonl and works on exactly the tweets found there. Needs
config/weather.yaml gee_project and an Earth Engine login (earthengine authenticate). Tweets that already
have weather are skipped, so a stopped run continues where it stopped.
Writes outputs/runs/main/weather/<event>.jsonl and link/<event>.jsonl; log appended to run.log.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))      # so "import geoalign" works

from geoalign import pipeline                                       # noqa: E402
from geoalign.cache import Cache                                    # noqa: E402
from geoalign.store import included_events, load_tweets, run_root  # noqa: E402
from geoalign.tools.weather import ERA5                             # noqa: E402

RUN = "main"


def main():
    out_dir = run_root(RUN)
    sites_dir = out_dir / "sites"
    if not sites_dir.exists():
        sys.exit(f"{sites_dir} not found: run  python geoalign/scripts/run.py --until sites  first")
    pipeline.log_to(out_dir / "run.log")

    cache = Cache()
    ctx = pipeline.Context(run=RUN, cache=cache, llm=None)
    events = [e for e in included_events() if ctx.store("sites").path(e).exists()]
    done = {e: ctx.store("sites").done_ids(e) for e in events}
    tweets = [t for e in events for t in load_tweets([e]) if t.tweet_id in done[e]]
    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}  weather.py  tweets with sites={len(tweets)}  events={len(events)}")

    ctx.weather = ERA5(cache=cache)
    for name in ("weather", "link"):
        counts = pipeline.run_stage(ctx, name, tweets)
        print(f"[{name}] {json.dumps(counts, sort_keys=True)}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
