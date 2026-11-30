"""Run Path 1, one step at a time. Check each step's output before running the next.

    python scripts/run.py --stage 1              # Reader (vLLM)
    python scripts/run.py --stage 2              # gazetteer: candidate rows per place, settles clear ones, no LLM
    python scripts/run.py --stage 3              # Resolver picks a row for the rest (vLLM, no thinking)
    python scripts/run.py --stage 4              # sites
    python scripts/run.py --stage 5              # weather from Earth Engine (needs gee_project, no vLLM)
    python scripts/run.py --stage 6              # link
    python scripts/run.py --stage 1 2 --limit 20 # several steps; first 20 tweets of each event

--stage N [N ...]  step(s) to run, in the order given:
    1 normalize + reader   2 router + gazetteer   3 resolver   4 sites   5 weather   6 link
--limit N          first N tweets of each included event (default: all)

A step works on the tweets the step before has written; tweets it has not written yet are held back
(counted as held_back) and done by a later run. Each step only does the tweets it has not done yet, so a
stopped run resumes. To redo a step, delete outputs/runs/main/<stage>/ for its stages (and the later ones).

Settings live in config/ (models.yaml: vLLM server and models; weather.yaml: gee_project; thresholds.yaml).

Writes to outputs/runs/main/:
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
LLM_STEP = {"reader": "reader", "resolver": "resolver"}             # stage -> model entry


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
    ap.add_argument("--stage", type=int, nargs="+", required=True, choices=sorted(pipeline.STEPS),
                    help="step(s) to run: 1 reader, 2 gazetteer, 3 resolver, 4 sites, 5 weather, 6 link")
    args = ap.parse_args()

    out_dir = run_root(RUN)
    pipeline.log_to(out_dir / "run.log")

    stages = [s for n in args.stage for s in pipeline.STEPS[n]]
    tweets = [t for e in included_events() for t in load_tweets([e])[: args.limit]]
    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}  tweets={len(tweets)}  limit={args.limit}  steps={args.stage}  stages={stages}")

    cache = Cache()
    ctx = pipeline.Context(run=RUN, cache=cache, llm=None)
    llm_stages = [s for s in stages if s in LLM_STEP and ctx.store(s).pending(tweets)]
    llm = None
    if llm_stages:                                       # vLLM is needed only if an LLM step has work left
        llm = ctx.llm = LLM(cache)
        llm.health_check(sorted({llm.model_for(LLM_STEP[s]) for s in llm_stages}))
    if {"gazetteer", "resolver", "sites"} & set(stages):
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
