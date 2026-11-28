"""Run the Path 1 pipeline: normalize -> reader -> router -> resolver -> lookup -> sites -> weather -> link.

    python geoalign/scripts/run.py --limit 20 --until sites     # smoke test: 20 tweets per event, no weather
    python geoalign/scripts/run.py --until sites                # every tweet, no weather
    python geoalign/scripts/run.py                              # every tweet, + weather and link

--limit N   first N tweets of each included event (default: all)
--until S   last stage to run (default: link)

Settings live in config/ (models.yaml: vLLM server and models; weather.yaml: gee_project; thresholds.yaml).
Each stage only does the tweets it has not done yet, so a stopped run resumes and a larger run continues
a smaller one. To start again from zero, delete geoalign/outputs/.

Writes to geoalign/outputs/runs/main/:
  <stage>/<event>.jsonl   results of each stage
  run.log                 everything this script prints, every run appended
  llm_outputs.txt         every model output as written (stage | tweet, the thinking if on, the raw JSON)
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
from geoalign.store import included_events, load_tweets, require_profile_fields, run_root   # noqa: E402

RUN = "main"                                                         # output folder outputs/runs/main/
LLM_STEP = {"reader": "reader", "resolver": "resolver", "lookup": "resolver_tie"}   # stage -> model entry


class Tee:
    """Write to the screen and to run.log at the same time."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()


def write_llm_outputs(cache: Cache, path: Path) -> None:
    with open(path, "w") as fh:
        for stage, tweet, raw, thinking in cache.llm_outputs():
            fh.write(f"===== {stage} | {tweet}\n")
            if thinking:
                fh.write(f"--- thinking\n{thinking.strip()}\n--- answer\n")
            fh.write(f"{raw}\n\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="first N tweets of each event (default: all)")
    ap.add_argument("--until", default="link", choices=pipeline.ORDER, help="last stage to run (default: link)")
    args = ap.parse_args()

    out_dir = run_root(RUN)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "run.log", "a")
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)

    stages = pipeline.ORDER[: pipeline.ORDER.index(args.until) + 1]
    tweets = [t for e in included_events() for t in load_tweets([e])[: args.limit]]
    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}  tweets={len(tweets)}  limit={args.limit}  stages={stages}")

    cache = Cache()
    llm = LLM(cache) if LLM_STEP.keys() & set(stages) else None
    ctx = pipeline.Context(run=RUN, cache=cache, llm=llm)
    if llm is not None:
        llm.health_check(sorted({llm.model_for(LLM_STEP[s]) for s in stages if s in LLM_STEP}))
    if {"resolver", "lookup", "sites"} & set(stages):
        from geoalign.tools.boundaries import Boundaries
        from geoalign.tools.gazetteer import Gazetteer
        from geoalign.tools.nominatim import Nominatim
        ctx.gazetteer = Gazetteer(cache=cache)
        ctx.boundaries = Boundaries(nominatim=Nominatim(cache))        # OpenStreetMap outlines for islands
    if "weather" in stages:
        from geoalign.tools.weather import ERA5
        ctx.weather = ERA5(cache=cache)

    events = sorted({t.event for t in tweets})
    for name in stages:                                  # check every profile field before any work
        require_profile_fields(events, pipeline.PROFILE_FIELDS.get(name, []))
    for name in stages:
        counts = pipeline.run_stage(ctx, name, tweets)
        print(f"[{name}] {json.dumps(counts, sort_keys=True)}")

    if llm is not None:
        print("\nLLM calls (stage, model, calls, invalid rate, mean s):")
        for r in cache.llm_stats():
            print(f"  {r['stage']:<13} {r['model']:<24} {r['calls']:>6} {r['invalid_rate']:>7.1%} "
                  f"{r['mean_seconds'] or 0:>7.2f}")
        write_llm_outputs(cache, out_dir / "llm_outputs.txt")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()
